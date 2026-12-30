# SPDX-License-Identifier: Apache-2.0
"""Single-host TP8 check of W8A8 + all-reduce + HC in one model-RI recording.

Requires eight exclusively allocated 910As. Optional timing covers only this fragment, not decode.
Only the routed weights can come from a checkpoint. No vLLM workers or model
code are started; the shared contribution, HC operands and routes are generated.
"""

import argparse
import ctypes as ct
import json
import math
import os
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import SafetensorError, safe_open

if __package__:
    from . import bench_ri_joined_910a as bench
    from . import check_environment, probe_int8_moe as experts, ri_decode_910a as decode
    from . import probe_ri_draft_tp8_910a as draft_probe
    from . import probe_ri_pair_tp8_910a as pair_probe
    from .probe_fused_moe_910a import synthetic_shard
    from .probe_ri_int8_910a import _check_joined
else:
    import bench_ri_joined_910a as bench
    import check_environment
    import probe_int8_moe as experts
    import probe_ri_draft_tp8_910a as draft_probe
    import probe_ri_pair_tp8_910a as pair_probe
    import ri_decode_910a as decode
    from probe_fused_moe_910a import synthetic_shard
    from probe_ri_int8_910a import _check_joined


TP = 8
_TIMEOUT = timedelta(seconds=210)


def _checkpoint(model, layer):
    """Resolve only the two files needed by all ranks, before opening a device."""
    root = model.resolve(strict=True)
    index = root / "model.safetensors.index.json"
    if not index.is_file() or index.is_symlink() or not 0 <= layer < 40:
        raise ValueError("Expected a local Qwen4 index and target layer 0..39")
    mapping = json.loads(index.read_bytes())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    paths = {}
    for part, shape in (("gate_up_proj", (256, 1024, 2048)), ("down_proj", (256, 2048, 512))):
        rel = Path(mapping[prefix + part])
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
            raise ValueError("Expected local safetensors shard paths within the supplied snapshot")
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Expert shard outside the supplied snapshot or not a file")
        # Validate both tensor headers before spawning, not eight times after
        # establishing the communicators. Never treat a packed INT8 file as FP16.
        with safe_open(path, framework="pt", device="cpu") as reader:
            tensor = reader.get_slice(prefix + part)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() not in ("F16", "BF16", "F32"):
                raise ValueError(f"Unexpected shape or dtype for {part}")
        paths[part] = path
    return prefix, paths


def _shard(checkpoint, rank):
    if not 0 <= rank < TP:
        raise ValueError("Not a TP8 rank")
    if checkpoint is None:
        return synthetic_shard(TP, torch.Generator(device="cpu").manual_seed(918 + rank))
    return experts._slice_shard(*checkpoint, TP, rank)


def _check_mappings(home, maps=Path("/proc/self/maps")):
    mapped = set()
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            mapped.add(Path(fields[5]))
    for name in ("libhccl.so", "libascendcl.so", "libruntime.so"):
        expected = (home / "lib64" / name).resolve(strict=True)
        actual = {p for p in mapped if p.name.removesuffix(" (deleted)") == name or p.name.startswith(name + ".")}
        if actual != {expected}:
            raise RuntimeError(f"Missing or mixed CANN mappings for {name}")


class _PrivateSum:
    """Raw HCCL on the explicit recording stream, separate from c10d's group.

    CANN hccl_types.h: HcclRootInfo is 4108 bytes, FP16=3 and SUM=0.
    Keep this narrow probe independent of the full vLLM platform imports.
    """

    def __init__(self, home, store, rank, device):
        self.device = device
        self.calls = 0
        self.lib = ct.CDLL(str((home / "lib64/libhccl.so").resolve(strict=True)))
        ptr, u32 = ct.c_void_p, ct.c_uint32
        for name, types in {
            "HcclGetRootInfo": [ptr],
            "HcclCommInitRootInfo": [u32, ptr, u32, ct.POINTER(ptr)],
            "HcclAllReduce": [ptr, ptr, ct.c_uint64, ct.c_int, ct.c_int, ptr, ptr],
            "HcclCommDestroy": [ptr],
        }.items():
            function = getattr(self.lib, name)
            function.argtypes = types
            function.restype = ct.c_int
        info = ct.create_string_buffer(4108)
        if rank == 0:
            self._call("HcclGetRootInfo", ct.byref(info))
            store.set("ri-root", info.raw)
        else:
            data = store.get("ri-root")
            if len(data) != ct.sizeof(info):
                raise RuntimeError("Invalid HCCL root information")
            info.raw = data
        self.comm = ptr()
        self._call("HcclCommInitRootInfo", TP, ct.byref(info), rank, ct.byref(self.comm))
        if not self.comm.value:
            raise RuntimeError("No private HCCL communicator")

    def _call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")

    def __call__(self, x):
        if (
            not self.comm.value
            or torch.npu.current_device() != self.device.index
            or x.device != self.device
            or x.dtype != torch.half
            or x.shape not in ((1, 2048), (2, 2048))
            or not x.is_contiguous()
            or x.storage_offset()
            or x.data_ptr() % 32
        ):
            raise ValueError("Expected aligned FP16 rows on the private HCCL device")
        out = torch.empty_like(x)
        stream = torch.npu.current_stream(self.device).npu_stream
        self._call("HcclAllReduce", x.data_ptr(), out.data_ptr(), x.numel(), 3, 0, self.comm, stream)
        self.calls += 1
        return out

    def close(self):
        if self.comm.value:
            try:
                torch.npu.synchronize(self.device)
            finally:
                self._call("HcclCommDestroy", self.comm)
                self.comm = ct.c_void_p()


class _SumRegion(decode._StreamBound):
    def __init__(self, device, n, reduce):
        self.device, self.reduce = device, reduce
        self.x = torch.zeros((n, 2048), dtype=torch.half, device="cpu").to(device)
        self.out = torch.empty_like(self.x)

    def compute(self):
        self.out.copy_(self.reduce(self.x))


def _eager(x, *_):
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


def _warm_sum(device, rank, fn):
    x = torch.full((1, 2048), rank + 1, dtype=torch.half, device="cpu")
    if not torch.equal(fn(x.to(device, copy=True)).cpu(), torch.full_like(x, 36)):
        raise RuntimeError("TP8 warm-up sum differs from CPU")


def _check_sums(device, rank, reduce, eager):
    """Both domains must pass known, exactly representable sums before any native expert launch."""
    _warm_sum(device, rank, reduce)
    for n in (1, 2):
        model = _SumRegion(device, n, reduce)
        grid = torch.arange(n * 2048, dtype=torch.int32, device="cpu").reshape(n, 2048)
        with decode._record(model) as replay:
            for step in (1, 2, 5, 1):
                inputs = [((grid * (i + 1) + step * (2 * i + 1)) % 23 - 11).half() for i in range(TP)]
                expected = sum(inputs)
                model.x.copy_(inputs[rank])
                model.out.fill_(float("nan"))
                ref = eager(model.x.clone())
                replay()
                if (
                    not torch.equal(model.out.cpu(), expected)
                    or not torch.equal(ref.cpu(), expected)
                    or not torch.equal(model.x.cpu(), inputs[rank])
                ):
                    raise RuntimeError(f"TP8 collective mismatch: rank={rank} rows={n} step={step}")
    # One warm-up plus warm-up and recording for each shape, never Python on replay.
    if reduce.calls != 5:
        raise RuntimeError("Unexpected private HCCL submissions during sum checks")


def _vote(store, step, rank, errors):
    # A unique local FileStore per launch. Only labels cross ranks, never tensors.
    key = f"check-{step}-"
    store.set(key + str(rank), json.dumps(errors).encode())
    votes = [json.loads(store.get(key + str(i))) for i in range(TP)]
    return {i: result for i, result in enumerate(votes) if result}


@contextmanager
def domains(rank, directory, home):
    import torch_npu

    if torch.npu.device_count() != TP:
        raise RuntimeError("Select exactly eight allocated 910As")
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    check_environment.check(device=True)
    if torch.npu.current_device() != rank or torch_npu.npu.get_soc_version() != 102:
        raise RuntimeError("Expected the selected 910A on this local rank")
    store = dist.FileStore(str(directory / "rendezvous"), TP)
    store.set_timeout(_TIMEOUT)

    def agree(errors):
        agree.votes += 1
        return _vote(store, agree.votes, rank, errors)

    agree.votes = 0
    with ExitStack() as stack:
        dist.init_process_group("hccl", rank=rank, world_size=TP, store=store, timeout=_TIMEOUT)
        stack.callback(dist.destroy_process_group)
        with torch.inference_mode():
            # Force c10d's lazy communicator setup on all ranks before creating
            # the second domain, in the same order as the device control.
            _warm_sum(device, rank, _eager)
            _check_mappings(home)
            reduce = _PrivateSum(home, store, rank, device)
            stack.callback(reduce.close)
            _check_sums(device, rank, reduce, _eager)
            yield device, reduce, agree
            _check_mappings(home)


def _worker(rank, directory, args):
    with domains(rank, directory, args.home) as (device, reduce, agree):
        op = experts.Int8Experts(*_shard(args.checkpoint, rank), args.int8_moe, device)
        timed = getattr(args, "time_joined", False)
        kwargs = {"comparison": bench.Comparison(device, agree)} if timed else {}
        result = _check_joined(op, args.hc, rank, reduce, _eager, agree, **kwargs)
        # Split adds one tail warm-up and recording per shape, never a
        # Python reduction during a timed replay.
        if agree.votes != 10 + (bench.EXTRA_VOTES if timed else 0) or reduce.calls != (13 if timed else 9):
            raise RuntimeError("Incomplete TP8 joined graph checks")
        if getattr(args, "check_draft_int8", False):
            from vllm_ascend.models.qwen4_exp import hc_910a

            result["draft"] = draft_probe.verify(hc_910a, rank, op, reduce, _eager, agree)
            # One prompt vote, then per decode: staging, two route checks,
            # comparison, final audit, isolation. Two sums per evaluation.
            if agree.votes != 10 + 1 + 6 * 6 or reduce.calls != 9 + 2 * 2 * 2 + 6 * 2 * 2:
                raise RuntimeError("Unexpected draft votes or Python HCCL submissions")
        if getattr(args, "check_pair", False):
            from vllm_ascend.attention import gdn_910a
            from vllm_ascend.models.qwen4_exp import hc_910a

            shard = synthetic_shard(TP, torch.Generator(device="cpu").manual_seed(1918 + rank))
            other = experts.Int8Experts(*shard, args.int8_moe, device)
            del shard
            ordered = args.ordered_pair
            extra = {}
            if args.pair_gdn is not None:
                extra["driver"] = pair_probe.fused_pair.load(gdn_910a, args.pair_gdn)
            combined = getattr(args, "pair_hc", False)
            if combined:
                extra["hc_driver"] = pair_probe.fused_hc.load(hc_910a, args.hc)
            result["pair"] = pair_probe.verify(
                hc_910a, gdn_910a, rank, (op, other), reduce, _eager, agree, ordered=ordered, **extra
            )
            # Both modes vote seven times: four block checks, two replay
            # votes (ordered: route recheck + comparison), then isolation.
            # Ordered also runs two eager private references per step.
            reference_sums = 8 * 2 * 4 if ordered else 0
            # Fused recurrence adds two live pre-commit checks and one
            # raw-vector vote after both replays.
            pair_votes = 10 if args.pair_gdn is not None else 7
            if combined:
                pair_votes += 5  # four live HC checks and one joint replay audit
            if agree.votes != 10 + 8 * pair_votes or reduce.calls != 9 + 2 * 2 * 4 + reference_sums:
                raise RuntimeError("Unexpected pair votes or Python HCCL submissions")
    # Success is only visible after graph, communicator and c10d teardown.
    with (directory / f"rank-{rank}.json").open("x") as file:
        json.dump(dict(rank=rank, layer=args.layer, **result), file, allow_nan=False)


def _collect(
    directory, layer, check_pair=False, ordered_pair=False, fused=False, *, combined=False, timed=False, draft=False
):
    if draft and (check_pair or timed or layer is not None):
        raise ValueError("Draft check requires isolated synthetic shards")
    if check_pair and timed:
        raise ValueError("Do not time a two-block check")
    if combined and not fused:
        raise ValueError("Fused HC requires fused GDN in the synthetic pair")
    if (ordered_pair and not check_pair) or (check_pair and layer is not None) or (fused and not ordered_pair):
        raise ValueError("Pair checks require synthetic shards")
    expected = pair_probe.ORDERED_EXPECTED if ordered_pair else pair_probe.EXPECTED
    label = "synthetic_ordered_pair_per_rank" if ordered_pair else "synthetic_pair_per_rank"
    maxima = {}
    if fused:
        label, expected = "synthetic_fused_gdn_pair_per_rank", pair_probe.GDN_EXPECTED
        maxima = dict.fromkeys(pair_probe.GDN_ERRORS, 0.0)
    if combined:
        label, expected = "synthetic_fused_gdn_hc_pair_per_rank", pair_probe.COMBINED_EXPECTED
        maxima = dict.fromkeys(pair_probe.COMBINED_ERRORS, 0.0)
    results, timings = [], []
    for rank in range(TP):
        report = json.loads((directory / f"rank-{rank}.json").read_bytes())
        error = report.pop("max_abs")
        if timed:
            timings.append(report.pop("timings", None))
        if draft and report.pop("draft", None) != draft_probe.EXPECTED:
            raise RuntimeError(f"Incomplete synthetic draft report from rank {rank}")
        if check_pair:
            pair = report.pop("pair", None)
            if not pair_probe.complete(pair, ordered_pair, fused, combined):
                raise RuntimeError(f"Incomplete two-block report from rank {rank}")
            for key in maxima:
                maxima[key] = max(maxima[key], pair[key])
        if (
            report != dict(rank=rank, layer=layer, graphs=2, checks=10, rows=15)
            or type(error) not in (float, int)
            or not math.isfinite(error)
            or error < 0
        ):
            raise RuntimeError(f"Incomplete TP8 report from rank {rank}")
        results.append(error)
    return dict(
        world=TP,
        routed="synthetic" if layer is None else "local_shards",
        layer=layer,
        shared_and_hc="synthetic",
        sum_checks_per_rank=8,
        graphs_per_rank=2,
        checks_per_rank=10,
        rows_per_rank=15,
        hc_max_abs=max(results),
        **({"fragment_timing": bench.summarize(timings)} if timed else {}),
        **({"synthetic_draft_int8_per_rank": draft_probe.EXPECTED} if draft else {}),
        **({label: expected} if check_pair else {}),
        **maxima,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Generate independent TP8 expert shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-pair", action="store_true", help="Also check two synthetic GDN/W8A8 blocks")
    mode.add_argument("--check-draft-int8", action="store_true", help="Also check a synthetic W8A8 draft suffix")
    mode.add_argument("--time-joined", action="store_true", help="Time checked split vs joined fixed-input replays")
    parser.add_argument(
        "--ordered-pair", action="store_true", help="With --check-pair, recompute projections and shared experts"
    )
    parser.add_argument("--pair-gdn", type=Path, help="Trusted GDN RI library; requires --ordered-pair")
    parser.add_argument(
        "--pair-hc", action="store_true", help="Also fuse four HC sites using --hc; requires --pair-gdn"
    )
    source.add_argument("--model", type=Path, help="Trusted local snapshot with regular safetensors files")
    parser.add_argument("--layer", type=int, help="Target layer 0..39, only with --model (default 0)")
    parser.add_argument("--int8-moe", type=Path, required=True, help="Trusted local W8A8 expert library")
    parser.add_argument("--hc", type=Path, required=True, help="Trusted local v2 HC library")
    args = parser.parse_args(argv)
    if args.synthetic and args.layer is not None:
        parser.error("--layer requires --model")
    if args.check_pair and not args.synthetic:
        parser.error("--check-pair requires --synthetic")
    if args.check_draft_int8 and not args.synthetic:
        parser.error("--check-draft-int8 requires --synthetic")
    if args.ordered_pair and not args.check_pair:
        parser.error("--ordered-pair requires --check-pair and --synthetic")
    if args.pair_gdn is not None and not args.ordered_pair:
        parser.error("--pair-gdn requires --ordered-pair, --check-pair and --synthetic")
    if args.pair_hc and args.pair_gdn is None:
        parser.error("--pair-hc requires --pair-gdn")
    if any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        parser.error("Use one standalone process, not a distributed launcher")
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7" or os.getenv("TASK_QUEUE_ENABLE") != "0":
        parser.error("Select 0,1,2,3,4,5,6,7 and set TASK_QUEUE_ENABLE=0")
    if not os.getenv("ASCEND_HOME_PATH") or not os.getenv("VLLM_910A_RUNTIME"):
        parser.error("Use run.sh with the selected CANN environment")
    try:
        args.home = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
        args.hc = args.hc.resolve(strict=True)
        args.int8_moe = args.int8_moe.resolve(strict=True)
        if not args.hc.is_file() or not args.int8_moe.is_file() or args.hc.samefile(args.int8_moe):
            raise ValueError("Expected two distinct native libraries")
        if args.pair_gdn is not None:
            args.pair_gdn = args.pair_gdn.resolve(strict=True)
            if not args.pair_gdn.is_file() or any(args.pair_gdn.samefile(p) for p in (args.hc, args.int8_moe)):
                raise ValueError("Expected a distinct GDN library")
        args.checkpoint = None
        if args.model is not None:
            args.layer = 0 if args.layer is None else args.layer
            args.checkpoint = _checkpoint(args.model, args.layer)
    except (OSError, KeyError, TypeError, ValueError, SafetensorError) as exc:
        parser.error(str(exc))
    with tempfile.TemporaryDirectory(prefix="joined-tp8-") as tmp:
        directory = Path(tmp)
        torch.multiprocessing.spawn(_worker, args=(directory, args), nprocs=TP, join=True)
        summary = _collect(
            directory,
            args.layer,
            args.check_pair,
            args.ordered_pair,
            args.pair_gdn is not None,
            combined=args.pair_hc,
            timed=args.time_joined,
            draft=args.check_draft_int8,
        )
    print("RI_JOINED_TP8_OK", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
