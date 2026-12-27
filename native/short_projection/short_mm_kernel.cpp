// SPDX-License-Identifier: Apache-2.0
// One block owns the full K reduction of 16 columns. Never accumulate via GM.
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_short_mm(
    GM_ADDR az_gm, GM_ADDR w_gm, GM_ADDR out_gm, GM_ADDR params_gm) {
    const __gm__ int32_t *p = (const __gm__ int32_t *)params_gm;
    const int32_t rows = p[0], k = p[1], n = p[2], tile = GetBlockIdx();
    if (rows < 1 || rows > 16 || (k != 2048 && k != 8192) ||
        n < 16 || n > 1536 || n % 16 || tile >= n / 16) return;
    constexpr int32_t part = 2048;
    TPipe pipe;
    TBuf<TPosition::A2> buf_a;
    TBuf<TPosition::B2> buf_b;
    TBuf<TPosition::CO1> buf_acc;
    TBuf<TPosition::VECCALC> buf_ub;
    pipe.InitBuffer(buf_a, 16 * part * sizeof(half));
    pipe.InitBuffer(buf_b, 16 * part * sizeof(half));
    pipe.InitBuffer(buf_acc, 16 * 16 * sizeof(float));
    pipe.InitBuffer(buf_ub, 16 * 16 * sizeof(float));
    LocalTensor<half> a = buf_a.Get<half>();
    LocalTensor<half> b = buf_b.Get<half>();
    LocalTensor<float> acc = buf_acc.Get<float>();
    LocalTensor<float> ub = buf_ub.Get<float>();
    GlobalTensor<half> az, w;
    GlobalTensor<float> out;
    az.SetGlobalBuffer((__gm__ half *)az_gm, 16 * k);
    w.SetGlobalBuffer((__gm__ half *)w_gm, n * k);
    out.SetGlobalBuffer((__gm__ float *)out_gm, rows * n);
    LoadData2DParams load;
    load.startIndex = 0; load.repeatTimes = part / 16; load.srcStride = 1;
    load.sid = 0; load.dstGap = 0; load.ifTranspose = false; load.addrMode = 0;
    MmadParams mm;
    mm.m = 16; mm.n = 16; mm.k = part;
    for (int32_t offset = 0; offset < k; offset += part) {
        LoadData(a, az[offset * 16], load);
        LoadData(b, w[(tile * k + offset) * 16], load);
        PipeBarrier<PIPE_ALL>();
        mm.cmatrixInitVal = offset == 0;
        Mmad(acc, a, b, mm);
        PipeBarrier<PIPE_M>();
        PipeBarrier<PIPE_ALL>();
    }
    DataCopyParams transfer;
    transfer.blockCount = 1; transfer.blockLen = 1;
    transfer.srcStride = 0; transfer.dstStride = 0;
    DataCopyEnhancedParams enhanced;
    enhanced.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(ub, acc, transfer, enhanced);
    PipeBarrier<PIPE_ALL>();
    DataCopyParams write;
    write.blockCount = rows; write.blockLen = 2;
    write.srcStride = 0; write.dstStride = (n - 16) / 8;
    DataCopy(out[tile * 16], ub, write);
    PipeBarrier<PIPE_ALL>();
}
