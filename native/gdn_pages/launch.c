// SPDX-License-Identifier: Apache-2.0
#include "../eager.h"

EMBED(gdn_pages);
static const char name[] = "qwen4_gdn_pages_910a";
static void *handle;
static int ready;

int gdn_pages_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = INSTALL(handle, gdn_pages, name);
        ready = !status;
    }
    return status;
}

// Each recorded read and write owns a separate persistent argument block.
typedef struct {
    rtArgsEx_t info;
    void *args[6];
} page_command_t;

size_t gdn_pages_bytes(void) { return sizeof(page_command_t); }

int gdn_pages_record(page_command_t *cmd, size_t bytes, void **p, size_t count, void *stream) {
    if (!ready || !cmd || bytes != sizeof(*cmd) || (uintptr_t)cmd % _Alignof(page_command_t) ||
        !p || count != 6 || !stream) return -1;
    *cmd = (page_command_t){0};
    for (size_t k = 0; k < count; ++k) {
        if (!p[k] || (uintptr_t)p[k] % 32) return -1;
        cmd->args[k] = p[k];
    }
    cmd->info.args = cmd->args;
    cmd->info.argsSize = sizeof(cmd->args);
    return rtKernelLaunchWithFlagV2(name, 33, &cmd->info, NULL, (rtStream_t)stream, 0, NULL);
}
