// SPDX-License-Identifier: Apache-2.0
// Move one live row of dense FP16 activations to [K/16, 16, 16].
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_short_pack(
    GM_ADDR x_gm, GM_ADDR az_gm, GM_ADDR params_gm) {
    const __gm__ int32_t *p = (const __gm__ int32_t *)params_gm;
    const int32_t t = GetBlockIdx(), rows = p[0], k = p[1];
    if (rows < 1 || rows > 16 || t >= rows || (k != 2048 && k != 8192)) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 8192 * sizeof(half));
    LocalTensor<half> row = storage.Get<half>();
    GlobalTensor<half> x, az;
    x.SetGlobalBuffer((__gm__ half *)x_gm, rows * k);
    az.SetGlobalBuffer((__gm__ half *)az_gm, 16 * k);
    DataCopy(row, x[t * k], k);
    PipeBarrier<PIPE_ALL>();
    DataCopyParams stride;
    stride.blockCount = k / 16;
    stride.blockLen = 1;
    stride.srcStride = 0;
    stride.dstStride = 15;
    DataCopy(az[t * 16], row, stride);
    PipeBarrier<PIPE_ALL>();
}
