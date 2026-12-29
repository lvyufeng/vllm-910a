// SPDX-License-Identifier: Apache-2.0
// The torch_npu worker owns the device, stream and every GM buffer. Eager
// launches and the persistent expert/HC bridge use the same kernel images.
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

// One descriptor per recording, owned by the caller until aclmdlRIDestroy.
// The bridge uses mode 1, four 2048-wide streams and FP32 affine values.
typedef struct {
    rtArgsEx_t info;
    void *args[7];
} bridge_command_t;

size_t hc_bridge_bytes(void) { return sizeof(bridge_command_t); }

int hc_bridge_record_v2(bridge_command_t *cmd, size_t bytes, uint32_t rows,
                        void **p, size_t count, void *stream) {
    if (!ready || (rows != 1 && rows != 2) || !p || count != 7 || !stream) return -1;
    if (!cmd || bytes != sizeof(*cmd) || (uintptr_t)cmd % _Alignof(bridge_command_t)) return -1;
    for (size_t k = 0; k < count; ++k) if (!p[k] || (uintptr_t)p[k] % 32) return -1;
    *cmd = (bridge_command_t){.args = {p[0], p[1], p[2], p[3], p[4], p[5], p[6]}};
    cmd->info.args = cmd->args;
    cmd->info.argsSize = sizeof(cmd->args);
    return rtKernelLaunchWithFlagV2(combine_name, rows * 4, &cmd->info, NULL,
                                   (rtStream_t)stream, 0, NULL);
}

// blocks = T * (H / 256); params = int32[4] {T, HC, H, 256}.
int hc_gate_mean_run(uint32_t blocks, void *gate, void *xn, void *out,
                     void *params, void *stream) {
    if (!ready || !blocks || blocks > 1024 || !stream || !gate || !xn || !out || !params) return -1;
    void *a[] = {gate, xn, out, params};
    return submit(gate_name, blocks, a, sizeof(a), (rtStream_t)stream);
}
