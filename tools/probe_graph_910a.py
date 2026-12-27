# SPDX-License-Identifier: Apache-2.0
"""Single-NPU graph API control. Does not capture vLLM or import the old stack."""

import argparse
import ctypes as ct
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch


class _Acl:
    """Use the selected CANN environment, not a hardcoded legacy library path."""

    def __init__(self):
        self.lib = ct.CDLL("libascendcl.so")
        ptr, flag = ct.c_void_p, ct.c_uint32
        out = ct.POINTER(ptr)
        for name, types in {
            "aclrtCreateStreamWithConfig": [out, flag, flag],
            "aclrtDestroyStream": [ptr],
            "aclmdlRIBuildBegin": [out, flag],
            "aclmdlRIBindStream": [ptr, ptr, flag],
            "aclmdlRIEndTask": [ptr, ptr],
            "aclmdlRIBuildEnd": [ptr, ptr],
            "aclmdlRIExecuteAsync": [ptr, ptr],
            "aclmdlRIDestroy": [ptr],
        }.items():
            fn = getattr(self.lib, name)
            fn.argtypes = types
            fn.restype = ct.c_int

    def __call__(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")


@contextmanager
def model_ri(acl, record, execution):
    """Build a single-stream model; the caller owns all static operands."""
    persistent, model = ct.c_void_p(), ct.c_void_p()
    with ExitStack() as stack:
        acl("aclrtCreateStreamWithConfig", ct.byref(persistent), 0, 4)  # ACL_STREAM_PERSISTENT
        stack.callback(acl, "aclrtDestroyStream", persistent)
        acl("aclmdlRIBuildBegin", ct.byref(model), 0)
        stack.callback(acl, "aclmdlRIDestroy", model)
        acl("aclmdlRIBindStream", model, persistent, 0)  # HEAD
        record(persistent.value)
        acl("aclmdlRIEndTask", model, persistent)
        acl("aclmdlRIBuildEnd", model, None)

        def replay():
            acl("aclmdlRIExecuteAsync", model, execution.npu_stream)
            execution.synchronize()

        yield replay


def verify_replay(x, y, out, replay, sync):
    """Poison the destination before every run, including the repeated input."""
    host = torch.arange(x.numel(), device="cpu").reshape(x.shape) % 17
    for a, b in [(1, 2), (-3, 4), (5, -7), (1, 2)]:
        left = (a * host).to(x.dtype)
        right = (b * (host + 1)).to(y.dtype)
        x.copy_(left)
        y.copy_(right)
        out.fill_(-1024)
        sync()
        replay()
        sync()
        torch.testing.assert_close(out.cpu(), left + right, rtol=0, atol=0)


def _cases(n):
    generator = torch.Generator(device="cpu").manual_seed(910)
    x = torch.randn((n, 2048), generator=generator, device="cpu").half()
    ids = torch.arange(n * 8, device="cpu", dtype=torch.int32).reshape(n, 8)
    weights = torch.randn((n, 8), generator=generator, device="cpu").softmax(-1).half()
    return [
        (x, ids, weights),
        (x, 255 - ids, weights),
        (x, 255 - ids, weights.flip(-1)),
        (-x, 255 - ids, weights.flip(-1)),
        (x, ids, weights),
    ]


def verify_experts(op, n):
    """Keep commands and data alive; make all eager oracles before recording."""
    from int8_experts_910a import _check_routes

    cases = _cases(n)
    refs = []
    for left, indices, routing in cases:
        _check_routes(left, routing, indices, left.device)
        refs.append(op(left.to(op.device), routing.to(op.device), indices.to(op.device)).cpu())
    if any(torch.equal(a, b) for a, b in zip(refs, refs[1:])) or not torch.equal(refs[0], refs[-1]):
        raise ValueError("eager controls must change on each update and repeat exactly")
    lib = op.lib
    lib.moe_record_bytes.argtypes = []
    lib.moe_record_bytes.restype = ct.c_size_t
    lib.moe_record.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        ct.POINTER(ct.c_void_p),
        ct.c_size_t,
        ct.c_void_p,
    ]
    lib.moe_record.restype = ct.c_int
    commands = ct.create_string_buffer(lib.moe_record_bytes())
    x, ids, weights = [t.to(op.device) for t in cases[0]]
    out = torch.empty_like(x)
    scratch = op.xz, op.sx, op.act, op.az, op.sa
    buffers = x, ids, weights, *op.packed, *scratch, out, *op.params[n]
    pointers = (ct.c_void_p * len(buffers))(*(t.data_ptr() for t in buffers))
    op.stream.synchronize()

    def record(stream):
        rc = lib.moe_record(commands, ct.sizeof(commands), n, op.width, pointers, len(buffers), stream)
        if rc:
            raise RuntimeError(f"moe_record failed: {rc}")

    with model_ri(_Acl(), record, op.stream) as replay:
        for case, ref in zip(cases, refs, strict=True):
            for dst, src in zip((x, ids, weights), case, strict=True):
                dst.copy_(src)
            for t in scratch:
                t.zero_()
            out.fill_(-1024)
            op.stream.synchronize()
            replay()
            torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    print(f"GRAPH_OK mode=ri-moe rows={n} width={op.width} exact_replays={len(cases)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "ri", "ri-moe"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--library", type=Path, help="Trusted local lib910a_moe.so with moe_record")
    args = parser.parse_args()
    if args.mode == "ri-moe" and not (args.library and args.model):
        parser.error("ri-moe requires --model and --library")
    if args.mode != "native" and os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 before starting the explicit model-RI process")
    from check_environment import check

    check(device=True)
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102 or torch.npu.device_count() != 1:
        parser.error("select one allocated 910A with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    if args.mode == "ri-moe":
        from probe_int8_moe import Int8Experts, load_shard

        w13, w2 = load_shard(args.model, 0, 8, 0)
        op = Int8Experts(w13, w2, args.library, "npu:0")
        for n in (1, 2):
            verify_experts(op, n)
        return
    execution = torch.npu.current_stream()
    x, y, out = [torch.ones((1, 2048), dtype=torch.float16, device="npu:0") for _ in range(3)]

    def add():
        torch.add(x, y, out=out)

    add()
    execution.synchronize()
    if args.mode == "native":
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            add()
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            add()
        verify_replay(x, y, out, graph.replay, torch.npu.synchronize)
    else:

        def record(handle):
            with torch.npu.stream(torch.npu.ExternalStream(handle)):
                add()

        with model_ri(_Acl(), record, execution) as replay:
            verify_replay(x, y, out, replay, execution.synchronize)
    print(f"GRAPH_OK mode={args.mode} op=add rows=1 width=2048 exact_replays=4", flush=True)


if __name__ == "__main__":
    main()
