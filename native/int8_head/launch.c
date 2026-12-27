// SPDX-License-Identifier: Apache-2.0
// Eager only. torch_npu owns the context, stream and all device allocations.
#include <stdint.h>
#include <stddef.h>
#include "rt_external_kernel.h"
#include "runtime/kernel.h"

// Keep both registered device binaries alive for the lifetime of this DSO.
#define EMBED(name)                                                               \
    __asm__(".pushsection .rodata\n.balign 64\n"                                 \
            ".global " #name "_start, " #name "_end\n"                           \
            ".hidden " #name "_start, " #name "_end\n"                           \
            #name "_start:\n.incbin \"" #name ".o\"\n" #name "_end:\n.popsection\n"); \
    extern const unsigned char name##_start[], name##_end[] __attribute__((visibility("hidden")))
EMBED(prep);
EMBED(head);

static const char prep_name[] = "qwen4_int8_prep_m";
static const char head_name[] = "qwen4_int8_lm_head";
static void *handles[2];

static int install(int i, const unsigned char *start, const unsigned char *end, const char *name) {
    rtDevBinary_t binary = {0};
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.data = start;
    binary.length = (uintptr_t)end - (uintptr_t)start;
    int rc = rtDevBinaryRegister(&binary, &handles[i]);
    if (rc) return rc;
    return rtFunctionRegister(handles[i], name, name, NULL, 0);
}

// Called under the Python registration lock; do not repeat a partial install.
int head_init(void) {
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        status = install(0, prep_start, prep_end, prep_name);
        if (!status) status = install(1, head_start, head_end, head_name);
    }
    return status;
}

static int submit(const char *stub, uint32_t blocks, void **args, size_t size, rtStream_t stream) {
    rtArgsEx_t info = {0};
    info.args = args;
    info.argsSize = (uint32_t)size;
    return rtKernelLaunchWithFlagV2(stub, blocks, &info, NULL, stream, 0, NULL);
}

int head_run(uint32_t rows, void *x, void *az, void *sx, void *w, void *sw,
             void *out, void *prep_params, void *head_params, void *stream) {
    if (!rows || rows > 16 || !handles[0] || !handles[1]) return -1;
    void *a[] = {x, az, sx, prep_params};
    void *b[] = {az, sx, w, sw, out, head_params};
    int rc = submit(prep_name, rows, a, sizeof(a), (rtStream_t)stream);
    return rc ? rc : submit(head_name, 64, b, sizeof(b), (rtStream_t)stream);
}
