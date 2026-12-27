// SPDX-License-Identifier: Apache-2.0
// Shared by the two independent eager DSOs. The torch_npu worker owns the
// device, context, stream and all GM buffers. This is not a graph capture ABI.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "rt_external_kernel.h"
#include "runtime/kernel.h"

// Hidden global symbols keep the object boundaries distinct in PIC builds.
// The embedded images and stubs live for the entire lifetime of the DSO.
#define EMBED(name)                                                               \
    __asm__(".pushsection .rodata\n.balign 64\n"                                 \
            ".global " #name "_start, " #name "_end\n"                           \
            ".hidden " #name "_start, " #name "_end\n"                           \
            #name "_start:\n.incbin \"" #name ".o\"\n" #name "_end:\n.popsection\n"); \
    extern const unsigned char name##_start[], name##_end[] __attribute__((visibility("hidden")))

static int install(void **handle, const unsigned char *start, const unsigned char *end,
                   const char *name) {
    if ((uintptr_t)end <= (uintptr_t)start) return -1;
    rtDevBinary_t binary = {0};
    binary.magic = RT_DEV_BINARY_MAGIC_ELF;
    binary.data = start;
    binary.length = (uintptr_t)end - (uintptr_t)start;
    int rc = rtDevBinaryRegister(&binary, handle);
    if (rc) return rc;
    return rtFunctionRegister(*handle, name, name, NULL, 0);
}

#define INSTALL(handle, image, name) install(&(handle), image##_start, image##_end, name)

static int submit(const char *stub, uint32_t blocks, void **args, size_t size, rtStream_t stream) {
    rtArgsEx_t info = {0};
    info.args = args;
    info.argsSize = (uint32_t)size;
    return rtKernelLaunchWithFlagV2(stub, blocks, &info, NULL, stream, 0, NULL);
}
