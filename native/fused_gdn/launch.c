// SPDX-License-Identifier: Apache-2.0
#include "../eager.h"

EMBED(gdn_recurrent);
static const char gdn_name[] = "qwen4_gdn_recurrent_910a";
static void *handle;
static int ready;

// Called under the Python registration lock; do not repeat a partial install.
int gdn_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handle, gdn_recurrent, gdn_name);
        ready = !status;
    }
    return status;
}

int gdn_run(uint32_t blocks, void *q, void *k, void *v, void *decay, void *beta,
            void *state_in, void *state_out, void *out, void *params, void *stream) {
    if (!ready || !blocks || blocks > 32 || !q || !k || !v || !decay || !beta ||
        !state_in || !state_out || !out || !params || !stream) return -1;
    void *args[] = {q, k, v, decay, beta, state_in, state_out, out, params};
    return submit(gdn_name, blocks, args, sizeof(args), (rtStream_t)stream);
}
