// SPDX-License-Identifier: Apache-2.0
// Dynamic gather/scatter of whole GDN components within strided hybrid pages.
// Addresses and sizes are in 16-bit words, including for FP32 SSM pages. No
// arithmetic or conversion is performed on cache data. Block zero handles
// the physical conv window and blocks 1..32 partition each SSM component.
#include "kernel_operator.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void qwen4_gdn_pages_910a(
    GM_ADDR conv, GM_ADDR ssm, GM_ADDR window, GM_ADDR states, GM_ADDR layout, GM_ADDR step) {
    const __gm__ int32_t *shape = (const __gm__ int32_t *)layout;
    const __gm__ int32_t *route = (const __gm__ int32_t *)step;
    const int32_t slots = shape[0], cs = shape[1], ss = shape[2];
    const int32_t cw = shape[3], sw = shape[4], rows = shape[5], write = shape[6];
    const int32_t s0 = route[0], s1 = route[1], offset = route[2];
    if ((write != 0 && write != 1) || (write && route[3] != 1)) return;
    if (rows < 1 || rows > 2 || s0 <= 0 || s0 >= slots || offset < 0 || offset > 1 ||
        s1 < 0 || s1 >= slots || s0 == s1 || ((rows == 2 || offset) && !s1)) return;
    if (cw <= 0 || cw > 8192 || cw % 16 || sw <= 0 || sw > 262144 || sw % 512 ||
        cs < cw || ss < sw || cs % 16 || ss % 16) return;
    const int32_t bid = (int32_t)GetBlockIdx();
    const int32_t count = bid ? sw / 32 : cw;
    const int32_t start = bid ? (bid - 1) * count : 0;
    const int32_t columns = (bid && write) ? rows : 1;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8192 * sizeof(half));
    LocalTensor<half> tile = buf.Get<half>();
    for (int32_t i = 0; i < columns; ++i) {
        const int32_t slot = (bid && (write ? i : offset)) ? s1 : s0;
        const uint64_t page_offset = (uint64_t)slot * (bid ? ss : cs) + start;
        GlobalTensor<half> page, local;
        page.SetGlobalBuffer((__gm__ half *)(bid ? ssm : conv) + page_offset, count);
        local.SetGlobalBuffer((__gm__ half *)(bid ? states : window) + i * sw + start, count);
        if (write) {
            DataCopy(tile, local, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(page, tile, count);
        } else {
            DataCopy(tile, page, count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(local, tile, count);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
