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

// TP8 model-RI only: one token, four heads, V=K=128, 16 rows per block.
// The caller retains separate storage for every token and capture until
// destruction. Never submit the eager launcher's stack arguments to RI.
typedef struct {
    rtArgsEx_t info;
    void *args[9];
} gdn_command_t;

size_t gdn_tp8_bytes(void) { return sizeof(gdn_command_t); }

int gdn_tp8_record(gdn_command_t *cmd, size_t bytes, void **p, size_t count, void *stream) {
    if (!ready || !cmd || bytes != sizeof(*cmd) || (uintptr_t)cmd % _Alignof(gdn_command_t) ||
        !p || count != 9 || !stream) return -1;
    for (size_t k = 0; k < count; ++k) {
        if (!p[k] || (uintptr_t)p[k] % 32) return -1;
        for (size_t j = 0; j < k; ++j) if (p[j] == p[k]) return -1;
    }
    *cmd = (gdn_command_t){0};
    for (size_t k = 0; k < count; ++k) cmd->args[k] = p[k];
    cmd->info.args = cmd->args;
    cmd->info.argsSize = sizeof(cmd->args);
    return rtKernelLaunchWithFlagV2(gdn_name, 32, &cmd->info, NULL, (rtStream_t)stream, 0, NULL);
}
