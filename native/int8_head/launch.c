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

// The caller retains the two launch descriptors and their addresses until
// aclmdlRIDestroy. The eager caller uses the same layout on the stack.
typedef struct {
    rtArgsEx_t info[2];
    void *prep[4], *head[6];
} head_commands_t;

size_t head_record_bytes(void) { return sizeof(head_commands_t); }

int head_record(head_commands_t *cmd, size_t bytes, uint32_t rows,
                void **p, size_t count, void *stream) {
    if (!ready || !rows || rows > 16 || !stream || !p || count != 8) return -1;
    if (!cmd || bytes != sizeof(*cmd) || (uintptr_t)cmd % _Alignof(head_commands_t)) return -1;
    for (size_t k = 0; k < count; ++k) if (!p[k]) return -1;
    enum { X, AZ, SX, W, SW, OUT, PREP_PARAMS, HEAD_PARAMS };
    *cmd = (head_commands_t){
        .prep = {p[X], p[AZ], p[SX], p[PREP_PARAMS]},
        .head = {p[AZ], p[SX], p[W], p[SW], p[OUT], p[HEAD_PARAMS]},
    };
    cmd->info[0].args = cmd->prep;
    cmd->info[0].argsSize = sizeof(cmd->prep);
    cmd->info[1].args = cmd->head;
    cmd->info[1].argsSize = sizeof(cmd->head);
    int rc = rtKernelLaunchWithFlagV2(prep_name, rows, &cmd->info[0], NULL, (rtStream_t)stream, 0, NULL);
    if (rc) return rc;
    return rtKernelLaunchWithFlagV2(head_name, 64, &cmd->info[1], NULL, (rtStream_t)stream, 0, NULL);
}

int head_run(uint32_t rows, void *x, void *az, void *sx, void *w, void *sw,
             void *out, void *prep_params, void *head_params, void *stream) {
    head_commands_t eager;
    void *p[] = {x, az, sx, w, sw, out, prep_params, head_params};
    return head_record(&eager, sizeof(eager), rows, p, 8, stream);
}
