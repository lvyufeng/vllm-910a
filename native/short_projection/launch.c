// SPDX-License-Identifier: Apache-2.0
#include "../eager.h"

EMBED(short_pack);
EMBED(short_mm);
static const char pack_name[] = "qwen4_short_pack";
static const char mm_name[] = "qwen4_short_mm";
static void *handles[2];
static int ready;

int short_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handles[0], short_pack, pack_name);
        if (!status) status = INSTALL(handles[1], short_mm, mm_name);
        ready = !status;
    }
    return status;
}

int short_run(uint32_t rows, uint32_t tiles, void *x, void *az, void *w,
              void *out, void *params, void *stream) {
    if (!ready || !rows || rows > 16 || !tiles || tiles > 96 ||
        !x || !az || !w || !out || !params || !stream) return -1;
    void *a[] = {x, az, params};
    void *b[] = {az, w, out, params};
    int rc = submit(pack_name, rows, a, sizeof(a), (rtStream_t)stream);
    return rc ? rc : submit(mm_name, tiles, b, sizeof(b), (rtStream_t)stream);
}
