// SPDX-License-Identifier: Apache-2.0
// Eager launcher for the two HyperConnection kernels ported from 910a-qwen.
// The torch_npu worker owns the device, stream and every GM buffer.  The
// functions below take an explicit stream and caller-owned buffers so a future
// model-RI adapter can add per-graph static argument storage without changing
// the kernel ABI (see native/int8_moe/launch.c for that pattern).
#include "../eager.h"

EMBED(hc_combine_norm);
EMBED(hc_gate_mean);
static const char combine_name[] = "qwen4_hc_combine_norm";
static const char gate_name[] = "qwen4_hc_gate_mean";
static void *handles[2];
static int ready;

int hc_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handles[0], hc_combine_norm, combine_name);
        if (!status) status = INSTALL(handles[1], hc_gate_mean, gate_name);
        ready = !status;
    }
    return status;
}

// blocks = T * HC; params = int32[6] {T, HC, H, mode, inj_count, eps_bits}.
// prev_inj is a 16-lane padded FP16 buffer; scale is the raw FP32 weight.
// Use a new symbol so the old, half-sized scale cannot be passed by mistake.
int hc_combine_norm_run_v2(uint32_t blocks, void *hidden, void *prev_block,
                        void *prev_inj, void *scale, void *combined,
                        void *xn, void *params, void *stream) {
    if (!ready || !blocks || blocks > 512 || !stream || !hidden || !prev_block || !prev_inj || !scale ||
        !combined || !xn || !params) {
        return -1;
    }
    void *a[] = {hidden, prev_block, prev_inj, scale, combined, xn, params};
    return submit(combine_name, blocks, a, sizeof(a), (rtStream_t)stream);
}

// blocks = T * (H / 256); params = int32[4] {T, HC, H, 256}.
int hc_gate_mean_run(uint32_t blocks, void *gate, void *xn, void *out,
                     void *params, void *stream) {
    if (!ready || !blocks || blocks > 1024 || !stream || !gate || !xn || !out || !params) return -1;
    void *a[] = {gate, xn, out, params};
    return submit(gate_name, blocks, a, sizeof(a), (rtStream_t)stream);
}
