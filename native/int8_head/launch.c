// SPDX-License-Identifier: Apache-2.0
#include "../eager.h"

EMBED(int8_prep_m);
EMBED(int8_lm_head);
static const char prep_name[] = "qwen4_int8_prep_m";
static const char head_name[] = "qwen4_int8_lm_head";
static void *handles[2];
static int ready;

// Called under the Python registration lock; do not repeat a partial install.
int head_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handles[0], int8_prep_m, prep_name);
        if (!status) status = INSTALL(handles[1], int8_lm_head, head_name);
        ready = !status;
    }
    return status;
}

int head_run(uint32_t rows, void *x, void *az, void *sx, void *w, void *sw,
             void *out, void *prep_params, void *head_params, void *stream) {
    if (!rows || rows > 16 || !ready) return -1;
    void *a[] = {x, az, sx, prep_params};
    void *b[] = {az, sx, w, sw, out, head_params};
    int rc = submit(prep_name, rows, a, sizeof(a), (rtStream_t)stream);
    return rc ? rc : submit(head_name, 64, b, sizeof(b), (rtStream_t)stream);
}
