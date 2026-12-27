// SPDX-License-Identifier: Apache-2.0
// Pre-quantization -> gate/SiLU/up -> re-quantization -> weighted down.
#include "../eager.h"
#include <string.h>

EMBED(int8_prep);
EMBED(int8_moe_gate_up);
EMBED(int8_moe_down);
static const char prep_name[] = "qwen4_int8_prep";
static const char gate_name[] = "qwen4_moe_int8_gate_up";
static const char down_name[] = "qwen4_moe_int8_down";
static void *handles[3];
static int ready;

int moe_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handles[0], int8_prep, prep_name);
        if (!status) status = INSTALL(handles[1], int8_moe_gate_up, gate_name);
        if (!status) status = INSTALL(handles[2], int8_moe_down, down_name);
        ready = !status;
    }
    return status;
}

// Each graph owns its launch descriptors until model-RI destruction. Keep the
// two prep launches separate: they use different shapes and addresses.
typedef struct {
    rtArgsEx_t info[4];
    void *args[4][8];
} commands_t;

size_t moe_record_bytes(void) { return sizeof(commands_t); }

// 256 experts, K=8, H=2048; each gate/up block handles four groups of 16.
static int launch(commands_t *cmd, uint32_t rows, uint32_t width, void **p, void *stream) {
    if (!ready || !rows || rows > 16 || (width != 64 && width != 128)) return -1;
    enum { X, IDS, WEIGHTS, WG, SG, WD, SD, XZ, SX, ACT, AZ, SA, OUT, PX, PG, PA, PD };
    const char *names[] = {prep_name, gate_name, prep_name, down_name};
    uint32_t blocks[] = {rows, rows * 8 * (width / 64), rows * 8, rows * 8};
    const uint32_t counts[] = {4, 7, 4, 8};
    const int indices[4][8] = {{X, XZ, SX, PX}, {XZ, SX, IDS, WG, SG, ACT, PG},
                               {ACT, AZ, SA, PA}, {AZ, SA, IDS, WEIGHTS, WD, SD, OUT, PD}};
    memset(cmd, 0, sizeof(*cmd));
    for (int j = 0; j < 4; ++j) {
        for (uint32_t k = 0; k < counts[j]; ++k) cmd->args[j][k] = p[indices[j][k]];
        cmd->info[j].args = cmd->args[j];
        cmd->info[j].argsSize = counts[j] * sizeof(void *);
        int rc = rtKernelLaunchWithFlagV2(names[j], blocks[j], &cmd->info[j], NULL,
                                         (rtStream_t)stream, 0, NULL);
        if (rc) return rc;
    }
    return 0;
}

int moe_run(uint32_t rows, uint32_t width, void *x, void *ids, void *weights,
            void *wg, void *sg, void *wd, void *sd, void *xz, void *sx,
            void *act, void *az, void *sa, void *out, void *px, void *pg,
            void *pa, void *pd, void *stream) {
    commands_t eager;
    void *p[] = {x, ids, weights, wg, sg, wd, sd, xz, sx, act, az, sa, out, px, pg, pa, pd};
    return launch(&eager, rows, width, p, stream);
}

int moe_record(commands_t *cmd, size_t bytes, uint32_t rows, uint32_t width,
               void **p, size_t count, void *stream) {
    if (!cmd || bytes != sizeof(*cmd) || (uintptr_t)cmd % _Alignof(commands_t)) return -1;
    if (!p || count != 17 || !stream) return -1;
    for (size_t k = 0; k < count; ++k) if (!p[k]) return -1;
    return launch(cmd, rows, width, p, stream);
}
