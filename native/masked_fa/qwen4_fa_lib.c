/* SPDX-License-Identifier: Apache-2.0
 *
 * Minimal ACL launcher for Qwen4 TBE masked flash-attention objects on
 * Ascend 910A.  On CANN 9.2 the legacy rtKernelLaunch path does not survive
 * manual ACL model-RI capture; rtKernelLaunchWithFlagV2 with a persistent
 * rtArgsEx_t block per launch site does.  The kernel objects are built
 * separately by native/masked_fa/build_kernel.py from an explicit local TBE
 * source directory.  This library never selects a device or stream.
 *
 * The slot below is an internal argument block only.  Callers keep their own
 * graph argument block (qwen4_fa_args_bytes / qwen4_fa_args_init /
 * qwen4_fa_launch_mask_args) and must keep it alive until aclmdlRIDestroy.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acl/acl.h"
#include "rt_external_kernel.h"
#include "runtime/kernel.h"

#define QFA_MAX_KERNELS 16
#define QFA_MAX_SLOTS 256

struct qfa_kernel {
    void *handle;
    char *name;
    void *object;
    int live;
};

/* Masked kernel argument order: q, k, v, attn_mask, o, l. */
struct qfa_args {
    void *ptrs[6];
    rtArgsEx_t args;
    int used;
};

static struct qfa_kernel g_kernels[QFA_MAX_KERNELS];
static int g_kernel_count;
static struct qfa_args g_slots[QFA_MAX_SLOTS];

int qwen4_fa_init(void) {
    /* Idempotent host-side init.  Never calls aclrtSetDevice. */
    static int attempted, status;
    if (!attempted) {
        attempted = 1;
        aclError rc = aclInit(NULL);
        status = (rc == ACL_SUCCESS || rc == ACL_ERROR_REPEAT_INITIALIZE) ? 0 : -1;
    }
    return status;
}

void *qwen4_fa_register(const char *obj_path, const char *kernel_name) {
    if (!obj_path || !kernel_name || !kernel_name[0]) return NULL;
    if (g_kernel_count >= QFA_MAX_KERNELS) return NULL;
    FILE *f = fopen(obj_path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    void *buf = malloc((size_t)size);
    if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    rtDevBinary_t bin;
    memset(&bin, 0, sizeof(bin));
    bin.magic = RT_DEV_BINARY_MAGIC_ELF;
    bin.version = 0;
    bin.data = buf;
    bin.length = (uint64_t)size;
    void *handle = NULL;
    if (rtDevBinaryRegister(&bin, &handle) != 0 || handle == NULL) {
        free(buf);
        return NULL;
    }
    size_t len = strlen(kernel_name);
    char *name = (char *)malloc(len + 1);
    if (!name) {
        free(buf);
        return NULL;
    }
    memcpy(name, kernel_name, len + 1);
    if (rtFunctionRegister(handle, name, name, NULL, 0) != 0) {
        free(name);
        free(buf);
        return NULL;
    }
    struct qfa_kernel *k = &g_kernels[g_kernel_count++];
    k->handle = handle;
    k->name = name;
    k->object = buf;
    k->live = 1;
    return handle;
}

static struct qfa_kernel *find_kernel(void *handle) {
    if (!handle) return NULL;
    for (int i = 0; i < g_kernel_count; i++) {
        if (g_kernels[i].handle == handle && g_kernels[i].live) return &g_kernels[i];
    }
    return NULL;
}

void qwen4_fa_release(void *handle) {
    /* Unregistering could invalidate a captured graph; only refuse new work. */
    struct qfa_kernel *k = find_kernel(handle);
    if (k) k->live = 0;
}

static int launch_args(struct qfa_args *slot, void *handle, uint32_t num_blocks,
                       void *q, void *k, void *v, void *mask, void *o, void *l,
                       void *stream) {
    if (!slot || !handle || num_blocks == 0 || !q || !k || !v || !mask || !o) return -1;
    struct qfa_kernel *entry = find_kernel(handle);
    if (!entry) return -1;
    slot->ptrs[0] = q;
    slot->ptrs[1] = k;
    slot->ptrs[2] = v;
    slot->ptrs[3] = mask;
    slot->ptrs[4] = o;
    slot->ptrs[5] = l;
    slot->args.args = (void *)slot->ptrs;
    slot->args.argsSize = (uint32_t)sizeof(slot->ptrs);
    slot->args.isNoNeedH2DCopy = 0;
    slot->used = 1;
    return (int)rtKernelLaunchWithFlagV2(
        (const void *)entry->name, num_blocks, &slot->args, NULL,
        (rtStream_t)stream, 0, NULL);
}

int qwen4_fa_launch_mask_slot(void *handle, const char *kernel_name,
                              uint32_t num_blocks, int slot, void *q, void *k,
                              void *v, void *mask, void *o, void *l,
                              void *stream) {
    (void)kernel_name;
    if (slot < 0 || slot >= QFA_MAX_SLOTS) return -1;
    return launch_args(&g_slots[slot], handle, num_blocks, q, k, v, mask, o, l, stream);
}

/* Caller-owned graph argument block.  Keep it alive until aclmdlRIDestroy. */
size_t qwen4_fa_args_bytes(void) { return sizeof(struct qfa_args); }

int qwen4_fa_args_init(void *storage, size_t bytes) {
    if (!storage || (uintptr_t)storage % _Alignof(struct qfa_args) ||
        bytes != sizeof(struct qfa_args)) return -1;
    memset(storage, 0, bytes);
    return 0;
}

int qwen4_fa_launch_mask_args(void *storage, size_t bytes, void *handle,
                              const char *kernel_name, uint32_t num_blocks,
                              void *q, void *k, void *v, void *mask, void *o,
                              void *l, void *stream) {
    struct qfa_kernel *entry = find_kernel(handle);
    if (!storage || (uintptr_t)storage % _Alignof(struct qfa_args) ||
        bytes != sizeof(struct qfa_args) || !entry || !kernel_name ||
        strcmp(entry->name, kernel_name) || !num_blocks || num_blocks > 32 || !stream) return -1;
    void *ptrs[] = {q, k, v, mask, o, l};
    for (size_t i = 0; i < 6; ++i) {
        if (!ptrs[i] || (uintptr_t)ptrs[i] % 32) return -1;
        for (size_t j = 0; j < i; ++j) if (ptrs[i] == ptrs[j]) return -1;
    }
    return launch_args((struct qfa_args *)storage, handle, num_blocks, q, k, v,
                       mask, o, l, stream);
}
