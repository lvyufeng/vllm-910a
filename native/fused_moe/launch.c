// SPDX-License-Identifier: Apache-2.0
// Local launcher for the two FP16 routed-expert kernels ported from
// 910a-qwen patches/qwen4_ascend/fused/qwen4_fused_lib.c.  The eager path
// keeps the original fused_moe_run ABI.  The graph path reuses the same
// kernels with a caller-owned persistent command block, so recording must
// never keep an rtArgsEx_t on the C stack.  No CUDA/ACL host library is
// linked; the torch_npu worker owns the device and stream.
#include "../eager.h"
#include <string.h>

EMBED(moe_gate_up);
EMBED(moe_down);
static const char gate_up_name[] = "qwen4_moe_gate_up";
static const char down_name[] = "qwen4_moe_down";
static void *handles[2];
static int ready;

int fused_moe_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handles[0], moe_gate_up, gate_up_name);
        if (!status) status = INSTALL(handles[1], moe_down, down_name);
        ready = !status;
    }
    return status;
}

int fused_moe_run(uint32_t rows, uint32_t topk, uint32_t intermediate,
                  uint32_t hidden, uint32_t experts, void *x, void *ids,
                  void *weights, void *gate_up, void *down, void *act,
                  void *out, void *params_gu, void *params_dn, void *stream) {
    if (!ready || !rows || !topk || rows > 128 / topk ||
        (intermediate != 64 && intermediate != 128) || hidden != 2048 ||
        experts != 256 || !x || !ids || !weights || !gate_up || !down || !act ||
        !out || !params_gu || !params_dn || !stream) return -1;
    void *gu_args[] = {x, ids, gate_up, act, params_gu};
    void *dn_args[] = {act, down, ids, weights, out, params_dn};
    uint32_t gu_blocks = rows * topk * (intermediate / 16);
    uint32_t dn_blocks = rows * (hidden / 128);
    int rc = submit(gate_up_name, gu_blocks, gu_args, sizeof(gu_args), (rtStream_t)stream);
    if (rc) return rc;
    return submit(down_name, dn_blocks, dn_args, sizeof(dn_args), (rtStream_t)stream);
}

// Persistent descriptors for one model-RI graph at one target layer.  The
// Python owner allocates this block, calls fused_moe_record() while capturing
// on the persistent stream and frees it only after aclmdlRIDestroy has
// completed.  The eager entry above never touches this block.
typedef struct {
    rtArgsEx_t info[2];
    void *args[2][6];
} fused_moe_commands_t;

size_t fused_moe_record_bytes(void) { return sizeof(fused_moe_commands_t); }

static int record_one(fused_moe_commands_t *cmd, uint32_t rows, uint32_t intermediate,
                      uint32_t hidden, uint32_t experts, void **p, void *stream) {
    if (!ready || !cmd || !stream || !(rows == 1 || rows == 2) ||
        !p || rows > 128 / 8 || (intermediate != 64 && intermediate != 128) ||
        hidden != 2048 || experts != 256) return -1;
    enum { X, IDS, WEIGHTS, GU, DN, ACT, OUT, PGU, PDN };
    for (size_t k = 0; k < 9; ++k) if (!p[k]) return -1;
    const char *names[2] = {gate_up_name, down_name};
    uint32_t blocks[2] = {rows * 8 * (intermediate / 16), rows * (hidden / 128)};
    const int counts[2] = {5, 6};
    const int indices[2][6] = {{X, IDS, GU, ACT, PGU}, {ACT, DN, IDS, WEIGHTS, OUT, PDN}};
    memset(cmd, 0, sizeof(*cmd));
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < counts[j]; ++k) cmd->args[j][k] = p[indices[j][k]];
        cmd->info[j].args = cmd->args[j];
        cmd->info[j].argsSize = counts[j] * sizeof(void *);
        int rc = rtKernelLaunchWithFlagV2(names[j], blocks[j], &cmd->info[j], NULL,
                                          (rtStream_t)stream, 0, NULL);
        if (rc) return rc;
    }
    return 0;
}

int fused_moe_record(fused_moe_commands_t *cmd, size_t bytes, uint32_t rows,
                     uint32_t intermediate, uint32_t hidden, uint32_t experts,
                     void **p, size_t count, void *stream) {
    if (!cmd || bytes != sizeof(*cmd)) return -1;
    if ((uintptr_t)cmd % _Alignof(fused_moe_commands_t)) return -1;
    if (!p || count != 9) return -1;
    return record_one(cmd, rows, intermediate, hidden, experts, p, stream);
}