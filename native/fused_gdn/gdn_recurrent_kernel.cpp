// SPDX-License-Identifier: Apache-2.0
// Adapted from the old 910A stack's
// patches/qwen4_ascend/fused/gdn_recurrent_chunk_kernel.cpp (Apache-2.0).
// The Python launcher owns all callers, dynamic state slots and two-slot
// rollback; both host launchers use this same single-segment recurrence.

/*
 * Fused Gated DeltaNet recurrence kernel for Ascend 910A (dav-c100).
 *
 * Replaces the per-token torch ops of the delta-rule recurrence:
 *   for t in range(T):
 *       ssm *= decay[t]
 *       proj = ssm @ k[t]
 *       vhat = (v[t] - proj) * beta[t]
 *       ssm += vhat[:, None] * k[t][None, :]
 *       o[t] = ssm @ q[t]
 *
 * Layouts (per TP rank):
 *   q, k       : [T, HV, K]    float32   (q already scaled and L2-normalized)
 *   v          : [T, HV, V]    float32   (vLLM 0.36 eager path keeps FP32 v)
 *   decay, beta: [T, HV]       float32
 *   state_in   : [HV, V, K]    float32   (read once, contiguous)
 *   state_out  : [HV, V, K]    float32   (may alias state_in)
 *   o          : [T, HV, V]    float32
 *   params     : [4] int32 {T, HV, V, K}
 *
 * Unlike the old graph kernel there are no per-token [T, HV, V, K] rollback
 * snapshots and no fixed request/page layout. The caller commits state slots
 * itself (and invokes this kernel once per token for k=1 spec rollback).
 * T * HV <= 2048 and K == 128 are guarded by the Python launcher.
 *
 * Each block owns a contiguous slice of V rows for one head; all rows of the
 * state are independent, so the recurrence parallelizes over (HV * V).
 */
#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void qwen4_sync_v_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
}
__aicore__ inline void qwen4_sync_s_to_v() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(ev);
    WaitFlag<HardEvent::S_V>(ev);
}
__aicore__ inline void qwen4_sync_mte2_to_s() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(ev);
    WaitFlag<HardEvent::MTE2_S>(ev);
}
__aicore__ inline void qwen4_sync_s_to_mte3() {
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(ev);
    WaitFlag<HardEvent::S_MTE3>(ev);
}

extern "C" __global__ __aicore__ void qwen4_gdn_recurrent_910a(
    GM_ADDR q_gm,
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    GM_ADDR decay_gm,
    GM_ADDR beta_gm,
    GM_ADDR state_in_gm,
    GM_ADDR state_out_gm,
    GM_ADDR o_gm,
    GM_ADDR params_gm) {
    const __gm__ int32_t* params = (const __gm__ int32_t*)params_gm;
    const int32_t T = params[0];
    const int32_t HV = params[1];
    const int32_t V = params[2];
    const int32_t K = params[3];

    const int32_t blocks = (int32_t)GetBlockNum();
    const int32_t bid = (int32_t)GetBlockIdx();
    const int32_t nsplit = blocks / HV;
    const int32_t h = bid / nsplit;
    const int32_t seg = bid % nsplit;
    const int32_t rows = V / nsplit;
    const int32_t row0 = seg * rows;

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_state;
    TBuf<TPosition::VECCALC> b_tmp;
    TBuf<TPosition::VECCALC> b_red;
    TBuf<TPosition::VECCALC> b_k;
    TBuf<TPosition::VECCALC> b_q;
    TBuf<TPosition::VECCALC> b_v;
    TBuf<TPosition::VECCALC> b_proj;
    TBuf<TPosition::VECCALC> b_vhat;
    TBuf<TPosition::VECCALC> b_o;
    TBuf<TPosition::VECCALC> b_decay;
    TBuf<TPosition::VECCALC> b_beta;
    pipe.InitBuffer(b_state, rows * K * sizeof(float));
    pipe.InitBuffer(b_tmp, K * sizeof(float));
    pipe.InitBuffer(b_red, 16 * sizeof(float));
    pipe.InitBuffer(b_k, K * sizeof(float));
    pipe.InitBuffer(b_q, K * sizeof(float));
    pipe.InitBuffer(b_v, rows * sizeof(float));
    pipe.InitBuffer(b_proj, rows * sizeof(float));
    pipe.InitBuffer(b_vhat, rows * sizeof(float));
    pipe.InitBuffer(b_o, rows * sizeof(float));
    // The old graph kernel kept 64-float staging; the chunked/eager launch
    // supports T * HV up to 2048 (guarded in Python).
    pipe.InitBuffer(b_decay, 2048 * sizeof(float));
    pipe.InitBuffer(b_beta, 2048 * sizeof(float));

    LocalTensor<float> state_ub = b_state.Get<float>();
    LocalTensor<float> tmp_ub = b_tmp.Get<float>();
    LocalTensor<float> red_ub = b_red.Get<float>();
    LocalTensor<float> k_ub = b_k.Get<float>();
    LocalTensor<float> q_ub = b_q.Get<float>();
    LocalTensor<float> v_ub = b_v.Get<float>();
    LocalTensor<float> proj_ub = b_proj.Get<float>();
    LocalTensor<float> vhat_ub = b_vhat.Get<float>();
    LocalTensor<float> o_ub = b_o.Get<float>();
    LocalTensor<float> decay_ub = b_decay.Get<float>();
    LocalTensor<float> beta_ub = b_beta.Get<float>();

    GlobalTensor<float> q_g;
    GlobalTensor<float> k_g;
    GlobalTensor<float> v_g;
    GlobalTensor<float> decay_g;
    GlobalTensor<float> beta_g;
    GlobalTensor<float> state_in_g;
    GlobalTensor<float> state_out_g;
    GlobalTensor<float> o_g;
    q_g.SetGlobalBuffer((__gm__ float*)q_gm, T * HV * K);
    k_g.SetGlobalBuffer((__gm__ float*)k_gm, T * HV * K);
    v_g.SetGlobalBuffer((__gm__ float*)v_gm, T * HV * V);
    decay_g.SetGlobalBuffer((__gm__ float*)decay_gm, T * HV);
    beta_g.SetGlobalBuffer((__gm__ float*)beta_gm, T * HV);
    state_in_g.SetGlobalBuffer((__gm__ float*)state_in_gm, HV * V * K);
    state_out_g.SetGlobalBuffer((__gm__ float*)state_out_gm, HV * V * K);
    o_g.SetGlobalBuffer((__gm__ float*)o_gm, T * HV * V);

    const uint64_t state_off = (uint64_t)(h * V + row0) * K;
    const uint32_t rows_elems = (uint32_t)(rows * K);

    // The Python launcher pads decay/beta to a multiple of 8 floats when
    // T * HV is not already aligned; the copied tail is never read.
    const uint32_t small_elems = (((uint32_t)(T * HV) + 7) / 8) * 8;
    DataCopy(decay_ub, decay_g, small_elems);
    DataCopy(beta_ub, beta_g, small_elems);
    DataCopy(state_ub, state_in_g[state_off], rows_elems);
    PipeBarrier<PIPE_ALL>();
    qwen4_sync_mte2_to_s();

    for (int32_t t = 0; t < T; ++t) {
        const uint64_t qk_off = (uint64_t)(t * HV + h) * K;
        const uint64_t v_off = (uint64_t)(t * HV + h) * V + row0;
        DataCopy(k_ub, k_g[qk_off], K);
        DataCopy(q_ub, q_g[qk_off], K);
        DataCopy(v_ub, v_g[v_off], rows);
        PipeBarrier<PIPE_ALL>();

        const float decay = decay_ub.GetValue(t * HV + h);
        const float beta = beta_ub.GetValue(t * HV + h);
        PipeBarrier<PIPE_ALL>();

        for (int32_t off = 0; off < (int32_t)rows_elems; off += 4096) {
            int32_t cnt = (int32_t)rows_elems - off;
            if (cnt > 4096) cnt = 4096;
            Muls(state_ub[off], state_ub[off], decay, cnt);
        }
        PipeBarrier<PIPE_V>();

        for (int32_t r = 0; r < rows; ++r) {
            Mul(tmp_ub, state_ub[r * K], k_ub, K);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red_ub[0], tmp_ub[0], 64, 1, 1, 1, 8);
            WholeReduceSum(red_ub[8], tmp_ub[64], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(red_ub[0], red_ub[0], red_ub[8], 1);
            qwen4_sync_v_to_s();
            proj_ub.SetValue(r, red_ub.GetValue(0));
            qwen4_sync_s_to_v();
        }
        qwen4_sync_s_to_v();

        Sub(vhat_ub, v_ub, proj_ub, rows);
        PipeBarrier<PIPE_V>();
        Muls(vhat_ub, vhat_ub, beta, rows);
        PipeBarrier<PIPE_V>();
        qwen4_sync_v_to_s();

        for (int32_t r = 0; r < rows; ++r) {
            const float vh = vhat_ub.GetValue(r);
            Muls(tmp_ub, k_ub, vh, K);
            PipeBarrier<PIPE_V>();
            Add(state_ub[r * K], state_ub[r * K], tmp_ub, K);
            PipeBarrier<PIPE_V>();
        }
        qwen4_sync_s_to_v();

        for (int32_t r = 0; r < rows; ++r) {
            Mul(tmp_ub, state_ub[r * K], q_ub, K);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red_ub[0], tmp_ub[0], 64, 1, 1, 1, 8);
            WholeReduceSum(red_ub[8], tmp_ub[64], 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Add(red_ub[0], red_ub[0], red_ub[8], 1);
            qwen4_sync_v_to_s();
            o_ub.SetValue(r, red_ub.GetValue(0));
            qwen4_sync_s_to_v();
        }
        qwen4_sync_s_to_mte3();

        DataCopy(o_g[v_off], o_ub, rows);
        PipeBarrier<PIPE_ALL>();
    }

    PipeBarrier<PIPE_ALL>();
    DataCopy(state_out_g[state_off], state_ub, rows_elems);
    PipeBarrier<PIPE_ALL>();
}
