// SPDX-License-Identifier: Apache-2.0
// Eager pre-quantization -> gate/SiLU/up -> re-quantization -> weighted down.
#include "../eager.h"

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

// 256 experts, K=8, H=2048; each gate/up block handles four groups of 16.
int moe_run(uint32_t rows, uint32_t width, void *x, void *ids, void *weights,
            void *wg, void *sg, void *wd, void *sd, void *xz, void *sx,
            void *act, void *az, void *sa, void *out, void *px, void *pg,
            void *pa, void *pd, void *stream) {
    if (!ready || !rows || rows > 16 || (width != 64 && width != 128)) return -1;
    void *a[] = {x, xz, sx, px};
    void *b[] = {xz, sx, ids, wg, sg, act, pg};
    void *c[] = {act, az, sa, pa};
    void *d[] = {az, sa, ids, weights, wd, sd, out, pd};
    rtStream_t s = (rtStream_t)stream;
    int rc = submit(prep_name, rows, a, sizeof(a), s);
    if (!rc) rc = submit(gate_name, rows * 8 * (width / 64), b, sizeof(b), s);
    if (!rc) rc = submit(prep_name, rows * 8, c, sizeof(c), s);
    if (!rc) rc = submit(down_name, rows * 8, d, sizeof(d), s);
    return rc;
}
