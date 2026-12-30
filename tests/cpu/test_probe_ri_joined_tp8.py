# SPDX-License-Identifier: Apache-2.0
"""Exercise the TP8 probe without an NPU, network rendezvous or checkpoint."""

import ctypes as ct
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file
from test_fused_hc import _Function
from test_live_int8_ri import FakeExperts, _record_guard
from test_ri_joined_bridge import _record, lab  # noqa: F401
from test_ri_native_bridge import rig as native_rig  # noqa: F401
from tools import probe_fused_hc_910a as hc
from tools import probe_ri_joined_tp8_910a as probe
from tools import ri_int8_910a as int8


def _index(root, layer=4, gate="gu.safetensors", down="d.safetensors"):
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    files = {prefix + "gate_up_proj": gate, prefix + "down_proj": down}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
    return prefix


def test_loaded_experts_are_disjoint_gate_up_and_down_slices(tmp_path, monkeypatch):
    prefix = _index(tmp_path)
    reads = []
    for name in ("gu.safetensors", "d.safetensors"):
        (tmp_path / name).touch()

    class Slice:
        def __init__(self, gate):
            self.gate = gate

        def get_dtype(self):
            return "BF16" if self.gate else "F16"

        def get_shape(self):
            return (256, 1024, 2048) if self.gate else (256, 2048, 512)

        def __getitem__(self, dims):
            assert dims[0] == slice(None) and len(dims) == (2 if self.gate else 3)
            if not self.gate:
                assert dims[1] == slice(None)
            start, end = dims[-1].start, dims[-1].stop
            reads.append((self.gate, start, end))
            # Distinguish gate/up rows and down columns without allocating a full shard.
            values = torch.arange(start, end, dtype=torch.float32)
            return values.view(1, -1, 1) if self.gate else values.view(1, 1, -1)

    @contextmanager
    def open_tensor(path, framework, device):
        assert framework == "pt" and device == "cpu"
        gate = path == tmp_path / "gu.safetensors"
        assert gate or path == tmp_path / "d.safetensors"
        key = prefix + ("gate_up_proj" if gate else "down_proj")
        yield NS(get_slice={key: Slice(gate)}.__getitem__)

    monkeypatch.setattr(probe, "safe_open", open_tensor)
    monkeypatch.setattr(probe.experts, "safe_open", open_tensor)
    shards = probe._checkpoint(tmp_path, 4)
    for rank in range(8):
        w13, w2 = probe._shard(shards, rank)
        assert w13.dtype == w2.dtype == torch.half and w13.is_contiguous() and w2.is_contiguous()
        lo, hi = rank * 64, (rank + 1) * 64
        assert reads[-3:] == [(True, lo, hi), (True, lo + 512, hi + 512), (False, lo, hi)]
        assert torch.equal(w13[0, :64, 0], w2[0, 0]) and torch.equal(w13[0, 64:, 0], w2[0, 0] + 512)
    # The original single-shard loader still slices TP4 without reading a full tensor.
    probe.experts.load_shard(tmp_path, 4, 4, 3)
    assert reads[-3:] == [(True, 384, 512), (True, 896, 1024), (False, 384, 512)]


@pytest.mark.parametrize("fault", ["index-link", "escape", "absolute", "symlink", "missing", "extension", "layer"])
def test_checkpoint_is_local_and_does_not_fall_back(tmp_path, fault):
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "outside.safetensors"
    outside.touch()
    name = {"absolute": str(outside), "escape": "../outside.safetensors", "extension": "gu.bin"}.get(
        fault, "gu.safetensors"
    )
    if fault == "index-link":
        _index(tmp_path)
        index = "model.safetensors.index.json"
        (root / index).symlink_to(tmp_path / index)
    else:
        _index(root, gate=name)
    if fault == "symlink":
        (root / name).symlink_to(outside)
    elif fault not in ("absolute", "escape", "missing"):
        (root / name).touch()
    (root / "d.safetensors").touch()
    with pytest.raises((ValueError, FileNotFoundError)):
        probe._checkpoint(root, 40 if fault == "layer" else 4)


def test_small_tensor_rejected_by_actual_header_reader(tmp_path):
    prefix = _index(tmp_path)
    save_file({prefix + "gate_up_proj": torch.ones(2, 2)}, tmp_path / "gu.safetensors")
    with pytest.raises(ValueError, match="shape or dtype"):
        probe._checkpoint(tmp_path, 4)


def test_cannot_reinterpret_packed_weight_as_fp16(tmp_path, monkeypatch):
    _index(tmp_path)
    (tmp_path / "gu.safetensors").touch()
    tensor = NS(get_shape=lambda: [256, 1024, 2048], get_dtype=lambda: "I8")
    monkeypatch.setattr(probe, "safe_open", lambda *a, **kw: nullcontext(NS(get_slice=lambda key: tensor)))
    with pytest.raises(ValueError, match="shape or dtype"):
        probe._checkpoint(tmp_path, 4)


def test_synthetic_weights_differ_per_rank_and_repeat(monkeypatch):
    monkeypatch.setattr(probe, "synthetic_shard", lambda tp, gen: (tp, gen.initial_seed()))
    assert [probe._shard(None, rank) for rank in range(8)] == [(8, 918 + rank) for rank in range(8)]
    with pytest.raises(ValueError, match="rank"):
        probe._shard(None, 8)


@pytest.mark.parametrize("fault", [None, "wrong_sum", "peer", "degenerate", "offset"])
def test_joined_checks_reject_corrupt_or_local_reductions(lab, monkeypatch, fault):  # noqa: F811
    monkeypatch.setattr(hc, "_modules", lambda: (lab.mod, lab.mod.hc_910a))
    monkeypatch.setattr(probe.decode, "_record", partial(_record, lab))
    monkeypatch.setattr(int8, "_record", _record_guard)
    op = FakeExperts()
    op.lib, op.stream = lab.moe, lab.stream
    if fault == "offset":
        convert = hc._to_device

        def bad_offset(sample, device):
            case = convert(sample, device)
            case["injection"] = sample["merged"][:, :4].clone()
            return case

        monkeypatch.setattr(hc, "_to_device", bad_offset)
    votes = []

    def agree(errors):
        votes.append(errors)
        return {6: ["residual"]} if fault == "peer" else {}

    def run():
        return probe._check_joined(
            op,
            lab.path,
            5,
            lambda x: x * (2 if fault == "degenerate" else 8),
            lambda x, *_: x.mul_({"wrong_sum": 4, "degenerate": 2}.get(fault, 8)),
            agree,
        )

    if fault:
        with pytest.raises(RuntimeError, match="differs from the original"):
            run()
        assert len(votes) == lab.released == 1
        if fault == "degenerate":
            assert "degenerate TP sum" in votes[0]
        if fault == "offset":
            assert "injection" in votes[0]
    else:
        result = run()
        assert result["graphs"] == lab.released == 2
        assert result["checks"] == len(votes) == 10 and result["rows"] == 15 and not any(votes)


@pytest.mark.parametrize("fault", [None, "warm", "eager", "record", "input", "stale", "extra"])
def test_private_and_eager_collectives_checked_against_cpu(monkeypatch, fault):
    rank = 3
    reduce = NS(calls=0)
    steps = iter((1, 2, 5, 1) * 2)

    def eager(x):
        if reduce.calls == 0:
            return x.fill_(36)
        grid = torch.arange(x.numel()).view_as(x)
        step = next(steps)
        assert torch.equal(x, ((grid * 4 + step * 7) % 23 - 11).half())
        reduce.ref = sum(((grid * (r + 1) + step * (2 * r + 1)) % 23 - 11).half() for r in range(8))
        return x.copy_(reduce.ref + int(fault == "eager"))

    def private(x):
        private.calls += 1
        reduce.calls += 1
        return x * (8 if fault == "warm" else 9)

    private.calls = 0

    @contextmanager
    def record(model):
        model.compute()
        model.compute()

        def replay():
            if fault != "stale":
                model.out.copy_(reduce.ref + int(fault == "record"))
            if fault == "input":
                model.x.zero_()
            if fault == "extra":
                private.calls += 1

        yield replay

    monkeypatch.setattr(probe.decode, "_record", record)
    if fault:
        with pytest.raises(RuntimeError, match="warm-up|collective mismatch|submissions"):
            probe._check_sums("cpu", rank, private, eager)
    else:
        probe._check_sums("cpu", rank, private, eager)
        assert private.calls == 5 and next(steps, None) is None


def test_store_votes_are_step_specific_and_reject_a_peer():
    store = torch.distributed.HashStore()
    for step in (1, 2):
        for rank in range(1, 8):
            store.set(f"check-{step}-{rank}", b'["sum"]' if step == 1 and rank == 4 else b"[]")
    assert probe._vote(store, 1, 0, []) == {4: ["sum"]}
    assert probe._vote(store, 2, 0, ["local"]) == {0: ["local"]}


def test_eight_local_store_clients_observe_identical_failures(tmp_path):
    def exchange(rank):
        store = torch.distributed.FileStore(str(tmp_path / "votes"), 8)
        store.set_timeout(timedelta(seconds=15))
        return [probe._vote(store, step, rank, ["norm"] if rank == step else []) for step in (3, 8, 0)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        votes = list(pool.map(exchange, range(8)))
    assert votes == [[{3: ["norm"]}, {}, {0: ["norm"]}]] * 8


@pytest.mark.parametrize("fault", [None, "foreign", "missing", "deleted"])
def test_cann_mappings_must_match_one_selected_toolkit(tmp_path, fault):
    home = tmp_path / "private kit"
    lib = home / "aarch64-linux/lib64"
    lib.mkdir(parents=True)
    (home / "lib64").symlink_to(lib, target_is_directory=True)
    paths = [lib / name for name in ("libascendcl.so", "libruntime.so", "libhccl.so")]
    for path in paths:
        path.touch()
    lines = [str(p) for p in paths]
    if fault == "foreign":
        lines.append(str(tmp_path / "libhccl.so.1"))
    if fault == "missing":
        lines.pop()
    if fault == "deleted":
        lines.append(lines[-1] + " (deleted)")
    maps = tmp_path / "maps"
    maps.write_text("".join(f"100-200 r-xp 00000000 01:00 42 {p}\n" for p in lines))
    with pytest.raises(RuntimeError, match="libhccl.so") if fault else nullcontext():
        probe._check_mappings(home, maps)


def test_private_sum_abi_stream_error_and_cleanup(tmp_path, monkeypatch):
    (tmp_path / "lib64").mkdir()
    (tmp_path / "lib64/libhccl.so").touch()
    log = []
    store = torch.distributed.HashStore()

    def root(p):
        ct.memset(p, 23, 4108)
        return 0

    def init(world, info, rank, out):
        assert world == 8 and ct.string_at(info, 4108) == bytes([23]) * 4108
        ct.cast(out, ct.POINTER(ct.c_void_p))[0] = 90 + rank
        return 0

    lib = NS(
        HcclGetRootInfo=_Function(root),
        HcclCommInitRootInfo=_Function(init),
        HcclAllReduce=_Function(lambda *args: log.append(args) or 0),
        HcclCommDestroy=_Function(lambda comm: log.append(comm.value) or 0),
    )
    npu = NS(
        current_device=lambda: None,
        current_stream=lambda dev: NS(npu_stream=12),
        synchronize=lambda dev: log.append("sync"),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(probe.ct, "CDLL", lambda path: lib)
    device = torch.device("cpu")
    for rank in (0, 7):
        op = probe._PrivateSum(tmp_path, store, rank, device)
        x = torch.ones(2, 2048, dtype=torch.half)
        y = op(x)
        assert log[-1] == (x.data_ptr(), y.data_ptr(), 4096, 3, 0, op.comm, 12)
        for bad in (x.float(), x[1:], x[:, ::2], x.T):
            with pytest.raises(ValueError):
                op(bad)
        assert op.calls == 1
        lib.HcclAllReduce.function = lambda *a: 7
        with pytest.raises(RuntimeError, match="HcclAllReduce failed: 7"):
            op(x)
        lib.HcclAllReduce.function = lambda *a: log.append(a) or 0
        op.close()
        op.close()
        assert log[-2:] == ["sync", 90 + rank]
        with pytest.raises(ValueError):
            op(x)
    store.set("ri-root", b"truncated")
    with pytest.raises(RuntimeError, match="root information"):
        probe._PrivateSum(tmp_path, store, 7, device)


@pytest.mark.parametrize(
    "fault,ordered",
    [(f, None) for f in (None, "domain", "sum", "expert", "votes", "destroy")]
    + [(f, "timed") for f in (None, "timing-sums", "timing-votes", "destroy")]
    + [(f, "draft") for f in (None, "draft-sums", "draft-votes", "destroy")]
    + [(f, mode) for mode in (False, True, "fused", "combined") for f in (None, "pair-sums", "pair-votes")],
)
def test_worker_releases_communicators_before_reporting(tmp_path, monkeypatch, fault, ordered):
    # Run the unmodified worker orchestration, not the NPU operations themselves.
    trace = []
    output = tmp_path / "rank-5.json"
    npu = NS(device_count=lambda: 8, current_device=lambda: 5, set_device=lambda r: trace.append(r))
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    original_device = torch.device
    monkeypatch.setattr(torch, "device", lambda kind, rank: original_device("cpu"))
    monkeypatch.setattr(probe.check_environment, "check", lambda device: trace.append("check"))
    monkeypatch.setattr(probe.dist, "init_process_group", lambda backend, **kw: trace.append(backend))
    monkeypatch.setattr(probe.dist, "destroy_process_group", lambda: trace.append("group closed"))
    monkeypatch.setattr(probe, "_check_mappings", lambda path: trace.append("mapped"))
    monkeypatch.setattr(probe, "_warm_sum", lambda *args: trace.append("warm"))
    monkeypatch.setattr(probe, "_shard", lambda ckpt, rank: (ckpt, rank))
    monkeypatch.setattr(probe.experts, "Int8Experts", lambda *args: args)
    monkeypatch.setattr(probe, "_vote", lambda store, step, rank, errors: {})

    def close():
        assert not output.exists()
        trace.append("private closed")
        if fault == "destroy":
            raise RuntimeError("destroy")

    def private(home, store, rank, dev):
        if fault == "domain":
            raise RuntimeError("domain")
        return NS(close=close, calls=0)

    def sums(dev, rank, reduce, eager):
        if fault == "sum":
            raise RuntimeError("sum")
        reduce.calls = 5

    def joined(op, hc_path, rank, reduce, eager, agree, *, comparison=None):
        assert op[:3] == (args.checkpoint, 5, "moe") and rank == 5
        assert (comparison is not None) == args.time_joined
        if fault == "expert":
            raise RuntimeError("expert")
        if comparison is not None:
            assert comparison.agree is agree
            for _ in range(218 - int(fault == "timing-votes")):
                assert not agree([])
            reduce.calls += 8 - int(fault == "timing-sums")
            return dict(graphs=2, checks=10, rows=15, max_abs=0, timings=[[1, 1, 0, "split", 3200000]])
        for _ in range(9 if fault == "votes" else 10):
            assert not agree([])
        reduce.calls += 4
        return dict(graphs=2, checks=10, rows=15, max_abs=0)

    monkeypatch.setattr(probe, "_PrivateSum", private)
    monkeypatch.setattr(probe, "_check_sums", sums)
    monkeypatch.setattr(probe, "_check_joined", joined)
    args = NS(home=tmp_path, checkpoint="checkpoint", layer=3, int8_moe="moe", hc="hc")
    args.time_joined = ordered == "timed"
    args.check_draft_int8 = ordered == "draft"
    if args.time_joined:
        monkeypatch.setattr(probe.bench, "Comparison", lambda device, agree: NS(agree=agree))
    elif args.check_draft_int8:
        args.layer, args.checkpoint = None, None
        monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp", NS(hc_910a="hc"))

        def draft(hc, rank, op, reduce, eager, agree):
            assert (hc, rank, op[0]) == ("hc", 5, None)
            for _ in range(37 - int(fault == "draft-votes")):
                assert not agree([])
            reduce.calls += 32 - int(fault == "draft-sums")
            return probe.draft_probe.EXPECTED

        monkeypatch.setattr(probe.draft_probe, "verify", draft)
    elif ordered is not None:
        fused = ordered in ("fused", "combined")
        args.pair_hc = ordered == "combined"
        args.pair_gdn = "fused.so" if fused else None
        args.check_pair, args.ordered_pair, args.layer, args.checkpoint = True, bool(ordered), None, None
        monkeypatch.setattr(probe.pair_probe.fused_pair, "load", lambda gdn, path: (gdn, path))
        monkeypatch.setattr(probe.pair_probe.fused_hc, "load", lambda hc, path: (hc, path))
        monkeypatch.setitem(sys.modules, "vllm_ascend.attention", NS(gdn_910a="gdn"))
        monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp", NS(hc_910a="hc"))
        monkeypatch.setattr(probe, "synthetic_shard", lambda tp, generator: ("second", 5))

        def pair(hc, gdn, rank, ops, reduce, eager, agree, *, ordered, driver=None, hc_driver=None):
            assert (hc, gdn, rank, ordered) == ("hc", "gdn", 5, args.ordered_pair)
            assert ops[0][0] is None and ops[1][0] == "second"
            assert driver == (("gdn", "fused.so") if fused else None)
            assert hc_driver == (("hc", "hc") if args.pair_hc else None)
            for _ in range((120 if args.pair_hc else 80 if fused else 56) - int(fault == "pair-votes")):
                assert not agree([])
            reduce.calls += (80 if ordered else 16) - int(fault == "pair-sums")
            if args.pair_hc:
                return dict(
                    probe.pair_probe.COMBINED_EXPECTED, **dict.fromkeys(probe.pair_probe.COMBINED_ERRORS, 0)
                )
            if fused:
                return dict(probe.pair_probe.GDN_EXPECTED, gdn_max_abs_raw=1e-7, gdn_max_abs_prefix=1e-6)
            return probe.pair_probe.ORDERED_EXPECTED if ordered else probe.pair_probe.EXPECTED

        monkeypatch.setattr(probe.pair_probe, "verify", pair)
    pattern = {
        "votes": "Incomplete",
        "pair-votes": "Unexpected pair",
        "pair-sums": "Unexpected pair",
        "timing-sums": "Incomplete",
        "timing-votes": "Incomplete",
        "draft-votes": "Unexpected draft",
        "draft-sums": "Unexpected draft",
    }
    with pytest.raises(RuntimeError, match=pattern.get(fault, fault)) if fault else nullcontext():
        probe._worker(5, tmp_path, args)
    assert trace[:4] == [5, "check", "hccl", "warm"]
    assert trace[-1] == "group closed"
    if fault != "domain":
        assert trace[-2] == "private closed"
    if fault:
        assert not output.exists()
    else:
        result = json.loads(output.read_bytes())
        assert result["rank"] == 5
        if args.time_joined:
            assert result["timings"] == [[1, 1, 0, "split", 3200000]]
        elif args.check_draft_int8:
            assert result["draft"] == probe.draft_probe.EXPECTED
        elif ordered is not None:
            assert result["pair"]["frozen"] == (0 if ordered else 112)


@pytest.fixture
def options(tmp_path, monkeypatch):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(tmp_path))
    files = [tmp_path / f for f in ("e.so", "hc.so")]
    for f in files:
        f.touch()
    return ["--int8-moe", str(files[0]), "--hc", str(files[1])]


@pytest.mark.parametrize("fault", ["none", "both", "layer", "rank", "cards", "queue", "dso", "model"])
def test_refuse_ambiguous_or_nested_launch(options, monkeypatch, fault, tmp_path):
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    source = ["--synthetic"]
    if fault in ("none", "model"):
        source = []
    if fault in ("model", "both"):
        source += ["--model", str(tmp_path)]
    if fault == "layer":
        source += ["--layer", "0"]
    if fault == "rank":
        monkeypatch.setenv("LOCAL_RANK", "0")
    if fault == "cards":
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    if fault == "queue":
        monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    if fault == "dso":
        options[-1] = options[1]
    with pytest.raises(SystemExit) as exc:
        probe.main(options + source)
    assert exc.value.code == 2


@pytest.mark.parametrize("fault", [None, "local", "missing", "duplicate", "layer", "nan", "count", "worker"])
def test_publish_only_after_all_workers_exit(tmp_path, monkeypatch, capsys, options, fault):
    source = ["--synthetic"]
    if fault == "local":
        monkeypatch.setattr(probe, "_checkpoint", lambda root, layer: (root, layer))
        source = ["--model", str(tmp_path), "--layer", "4"]
    locations = []

    def spawn(fn, args, nprocs, join):
        directory, config = args
        locations.append(directory)
        assert fn is probe._worker and nprocs == 8 and join
        assert (config.checkpoint is not None) == (fault == "local")
        for rank in range(7 if fault == "missing" else 8):
            record = dict(rank=rank, layer=config.layer, graphs=2, checks=10, rows=15, max_abs=rank * 0.0001)
            if rank == 7:
                if fault == "layer":
                    record["layer"] = 0
                if fault == "nan":
                    record["max_abs"] = float("nan")
                if fault == "duplicate":
                    record["rank"] = 6
                if fault == "count":
                    record["checks"] = 9
            (directory / f"rank-{rank}.json").write_text(json.dumps(record))
        if fault == "worker":
            raise RuntimeError("worker failed during teardown")

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    if fault not in (None, "local"):
        with pytest.raises((RuntimeError, FileNotFoundError)):
            probe.main(options + source)
        assert "RI_JOINED_TP8_OK" not in capsys.readouterr().out
    else:
        probe.main(options + source)
        tag, report = capsys.readouterr().out.split(" ", 1)
        data = json.loads(report)
        assert tag == "RI_JOINED_TP8_OK" and data["hc_max_abs"] == pytest.approx(0.0007)
        assert data["routed"] == ("local_shards" if fault else "synthetic")
        assert data["layer"] == (4 if fault else None) and data["shared_and_hc"] == "synthetic"
    assert locations and not locations[0].exists()
