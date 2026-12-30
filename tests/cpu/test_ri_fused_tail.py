# SPDX-License-Identifier: Apache-2.0
"""Exercise paged native recurrence with simulated raw DMA and saved ABI tables."""

import json
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_ri_gdn_tail import _case
from test_ri_pages import Native
from test_ri_pair_gdn import _CpuLib, _driver
from test_ri_projection import model
from tools import fast_worker_910a as fast
from tools import probe_ri_fused_tail_tp8_910a as probe
from tools import ri_fused_tail_910a as fused


class Lab:
    def __init__(self, patch, gdn):
        patch.setenv("TASK_QUEUE_ENABLE", "0")
        self.stream = NS(npu_stream=70)
        patch.setattr(torch, "npu", NS(current_stream=lambda _: self.stream), raising=False)
        self.lib = _CpuLib()
        self.driver = _driver(gdn, self.lib)
        self.decisions = []
        self.runs = []
        self.opened = self.closed = 0
        self.reject = self.fault = None

    def agree(self, msg):
        self.decisions.append(msg)
        result = dict.fromkeys(range(8), msg) if msg else {}
        if self.reject == len(self.decisions):
            result[2] = ["peer"]
        return result

    @contextmanager
    def record(self, region):
        saved = tuple(t.clone() for t in region.pools)
        region.execution = NS(npu_stream=70)
        region.compute()
        region.capture_stream = NS(npu_stream=80)
        self.stream.npu_stream = 80
        try:
            region.compute()
        finally:
            self.stream.npu_stream = 70
        assert all(probe.pages._bitwise_equal(a, b) for a, b in zip(saved, region.pools, strict=True))
        if self.fault == "warmup":
            region.pools[0][2].zero_()
            raise RuntimeError("failed recording")
        if self.fault == "early-write":
            region.step[3] = 1
        self.lib.install_replay(region.ssm)
        # Assert that both page transfers use the recorded base pools. The
        # nine native pointers may refer to neither pool nor any live slot.
        pools = {t.data_ptr() for pool in region.pools for t in pool}
        for transfer in (region.load, region.commit):
            assert tuple(transfer.pointers[:2]) == tuple(t.data_ptr() for t in region.pools)
        for step in region.ssm.steps:
            assert not set(step.pointers) & pools
        self.opened += 1

        def replay():
            self.runs.append(tuple(region.step.tolist()[:4]))
            region.compute()
            if callable(self.fault):
                self.fault(region)

        try:
            yield replay
        finally:
            self.closed += 1


def _sum(t):
    return t * 8


def _op(lab, reduce=_sum, agree=None):
    return fused.FusedGdnTail(
        lab.driver.gdn, Native, True, reduce, agree or lab.agree, driver=lab.driver, record=lab.record
    )


@pytest.mark.parametrize("case", probe._CASES)
def test_complete_pool_and_both_descriptors(monkeypatch, case):
    gdn = load_overlay("attention/gdn_910a.py")
    lab = Lab(monkeypatch, gdn)
    spec, ds, dtype = probe._CASES[case]
    stats = probe._case(
        gdn, Native, lab.driver, 3, "cpu", _sum, _sum, lab.agree, spec, ds, dtype, record=lab.record
    )
    assert lab.opened == lab.closed == 1 + int(spec)
    assert lab.lib.steps == stats["raw_checks"] == 2 * (12 if spec else 7)
    assert len(lab.lib.saved) == 2 * (3 if spec else 1)
    assert len(lab.decisions) == 58 and sum(bool(m) for m in lab.decisions) == 7
    assert stats["max_abs_prefix"] <= 2e-5 and stats["max_abs_raw"] <= 2e-5
    assert lab.runs == [
        (slots[0], slots[1] if spec else 0, resume - 1, write)
        for slots, resume, n in probe.pages._schedule(spec)
        if n < 3
        for write in (0, 1)
    ]
    assert gdn._fused_ssm is None


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize(
    "fault", ["before", "raw", "prefix", "cast", "gate", "untouched", "window", "tp", "route", "params", "async"]
)
def test_mismatch_restores_both_slots_and_never_exposes_core(monkeypatch, publish, fault):
    gdn, raw, layer, inputs = _case(dtype=torch.half)
    before = raw.clone()
    lab = Lab(monkeypatch, gdn)
    op = _op(lab)

    def corrupt(region):
        if bool(region.step[3]) != publish:
            return
        step = region.ssm.steps[0]
        if fault == "before":
            step.source.zero_()
        elif fault == "raw":
            step.raw.view(torch.int32)[0, 0, 0] ^= 1
        elif fault == "prefix":
            step.column.view(torch.int32)[0, 0, 0] ^= 1
        elif fault == "cast":
            region.states[0].view(torch.int32)[0, 1, 1] ^= 1
        elif fault == "gate":
            step.decay[-1] = 1
        elif fault == "untouched":
            region.pools[1][5].zero_()
        elif fault == "window":
            region.pools[0][2, -1].zero_()
        elif fault == "tp":
            region.result.add_(0.2)
        elif fault == "route":
            region.step[0] = 3
        elif fault == "params":
            region.commit.params[3] = 0
        else:
            raise RuntimeError("asynchronous error")

    lab.fault = corrupt
    core = torch.full((1, 4, 128), 99.0, dtype=torch.half)
    with ExitStack() as stack:
        op.install(stack, [layer])
        with pytest.raises(RuntimeError, match="GDN tail mismatch|asynchronous error"):
            layer._ri_gdn_tail_910a((2, 5), 1, *inputs(1), core)
        assert op.closed and not op.graphs and not op.calls and op.pending is None
        assert core.eq(99).all() and torch.equal(raw, before)
        assert len(lab.runs) == 1 + int(publish) and lab.closed == 1
    assert not hasattr(layer, "_ri_gdn_tail_910a") and "forward" not in vars(layer.out_proj)


@pytest.mark.parametrize("reject", range(1, 7))
def test_remote_failure_at_each_vote(monkeypatch, reject):
    gdn, raw, layer, inputs = _case()
    before = raw.clone()
    lab = Lab(monkeypatch, gdn)
    lab.reject = reject
    op = _op(lab)
    with ExitStack() as stack:
        op.install(stack, [layer])
        with pytest.raises(RuntimeError, match="peer"):
            probe.pages.forward(gdn, layer, inputs(2), (2, 4), 2)
        assert torch.equal(raw, before) and op.closed and not op.calls
        assert len(lab.decisions) == reject
        assert len(lab.runs) == max(0, (reject - 2) // 2)
        assert lab.opened == lab.closed


@pytest.mark.parametrize("fault", ["warmup", "early-write", "eager", "eager-drift", "hook"])
def test_fail_before_replay(monkeypatch, fault):
    gdn, raw, layer, inputs = _case()
    before = raw.clone()
    lab = Lab(monkeypatch, gdn)
    op = _op(lab)
    lab.fault = fault
    if fault == "eager":
        lab.driver.eager.backend.fail_after = 1
    if fault == "eager-drift":
        launch = lab.driver.eager.backend.launch

        def corrupt(*args):
            launch(*args)
            args[7].add_(1)

        lab.driver.eager.backend.launch = corrupt
    with ExitStack() as stack:
        op.install(stack, [layer])
        if fault == "hook":
            gdn._fused_ssm = object()
        with pytest.raises(RuntimeError, match="failed recording|route changed|reference failed|conflicting"):
            probe.pages.forward(gdn, layer, inputs(2), (2, 5), 1)
        assert not lab.runs and op.closed and not op.calls and torch.equal(before, raw)
        assert layer.out_proj.calls == int(fault in ("warmup", "early-write"))


@pytest.mark.parametrize("fault", ["pointer", "rebind", "launch", "gate", "weight", "pool"])
def test_stale_descriptor_is_never_replayed(monkeypatch, fault):
    gdn, raw, layer, inputs = _case()
    lab = Lab(monkeypatch, gdn)
    op = _op(lab)
    with ExitStack() as stack:
        op.install(stack, [layer])
        core = probe.pages.forward(gdn, layer, inputs(2), (2, 5), 1)
        layer.out_proj.forward(core.flatten(1))
        before = raw.clone()
        region = op.graphs[id(layer), 2][0]
        if fault == "pointer":
            region.load.pointers[0] = region.load.pointers[1]
        elif fault == "rebind":
            region.updates = region.updates.clone()
        elif fault == "launch":
            region.ssm.steps[1].params[1] = 8
        elif fault == "gate":
            region.ssm.steps[1].decay = region.ssm.steps[0].decay
        elif fault == "weight":
            layer.out_proj.weight = layer.out_proj.weight.clone()
        else:
            layer.kv_cache = tuple(t.clone() for t in layer.kv_cache)
        with pytest.raises(RuntimeError, match="staging failed"):
            probe.pages.forward(gdn, layer, inputs(2), (3, 4), 2)
        assert len(lab.runs) == 2 and torch.equal(before, raw) and op.closed


@pytest.fixture
def paths(tmp_path, monkeypatch):
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(tmp_path))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    files = (tmp_path / "pages.so", tmp_path / "gdn.so")
    for path in files:
        path.touch()
    return tuple(map(str, files))


def test_exclusive_cli_and_rpc(paths, monkeypatch, tmp_path):
    args = options("--ri-fused-gdn-tail", *paths, "--check-fast")
    args.interleave_ids = [1, 2, 3, 4]
    key = "ri_fused_gdn_tail"
    config = fast.configuration(args)
    assert config == {key: paths}
    args.mtp = True
    assert fast.configuration(args) == config
    for option, value in dict(
        check_fast=False,
        tp_size=4,
        ri_qsa=True,
        ri_gdn_tail=paths[0],
        ri_projection=True,
        ri_gdn=True,
        ri_pages=paths[0],
        fused_gdn=paths[1],
        ri_prompt=True,
        prompt_ids=[1],
        interleave_ids=[1, 2],
        max_num_batched_tokens=17,
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{option: value})))
    worker = fast.FastWorker()
    worker.rank, worker.model_runner = 5, object()
    alias = tmp_path / "alias.so"
    alias.hardlink_to(paths[0])
    for invalid in (True, [paths[0]], [paths[0], str(alias)], [paths[0], "missing.so"]):
        with pytest.raises(ValueError):
            worker.install_fast_910a({key: invalid}, True)
    with pytest.raises(ValueError, match="exclusive"):
        worker.install_fast_910a(dict(config, ri_projection=True), True)
    with pytest.raises(ValueError, match="exclusive"):
        worker.install_fast_910a(config, False)
    calls = []

    def attach(stack, runner, path, verify, *, fused_path):
        assert runner is worker.model_runner and (path, fused_path) == paths and verify
        stack.callback(calls.append, "release")
        return NS(stats=lambda: 99)

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    monkeypatch.setitem(sys.modules, "ri_gdn_tail_910a", NS(attach=attach))
    assert worker.install_fast_910a(config, True) == 5
    assert worker.fast_stats_910a() == (5, {key: 99})
    assert worker.release_fast_910a() == 5 and calls == ["release"]


@pytest.mark.parametrize("fault", [None, "steps", "tp4", "verify", "conflict", "preflight"])
def test_attachment_and_cleanup(monkeypatch, paths, fault):
    runner = model(True)
    runner.speculator.num_speculative_steps = 2 if fault == "steps" else 1
    tp = NS(world_size=4 if fault == "tp4" else 8, rank_in_group=0, device_communicator=NS())
    layers = []
    for block in [*runner.get_model().model.layers, *runner.speculator.model.model.layers]:
        if hasattr(block, "linear_attn"):
            layers.append(block.linear_attn)
            block.linear_attn.tp_size = tp.world_size
            proj = block.linear_attn.out_proj
        else:
            proj = block.self_attn.o_proj
        proj.tp_size = tp.world_size
        proj.weight = torch.empty((2048, 4096 // tp.world_size), dtype=torch.float16, device="meta")
    if fault == "conflict":
        layers[-1]._ri_pages_910a = object()
    events = []
    gdn = load_overlay("attention/gdn_910a.py")
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_tp_group=lambda: tp, get_pp_group=lambda: NS(world_size=1))
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention", NS(gdn_910a=gdn))
    monkeypatch.setattr(fused.tail.pages, "library", lambda _: Native)

    def prepare(module, path):
        assert module is gdn and path == paths[1]
        if fault == "preflight":
            raise ValueError("preflight")
        return _driver(gdn, _CpuLib())

    def domain(stack, group):
        stack.callback(events.append, "close")
        return _sum, object(), lambda _: {}

    monkeypatch.setattr(fused, "load", prepare)
    monkeypatch.setattr(fused.tail, "_domain", domain)
    with ExitStack() as stack:
        attach = partial(fused.tail.attach, stack, runner, paths[0], fault != "verify", fused_path=paths[1])
        if fault:
            with pytest.raises(ValueError):
                attach()
        else:
            op = attach()
            assert isinstance(op, fused.FusedGdnTail) and len(op.layers) == len(layers) == 30
            assert all(hasattr(t, "_ri_gdn_tail_910a") for t in layers)
            assert gdn._fused_ssm is None
    assert all("forward" not in vars(t.out_proj) and not hasattr(t, "_ri_gdn_tail_910a") for t in layers)
    assert events == (["close"] if fault in (None, "conflict") else [])


def test_thirty_independent_sites_and_graph_reuse(monkeypatch, paths):
    gdn = load_overlay("attention/gdn_910a.py")
    lab = Lab(monkeypatch, gdn)
    op = _op(lab)
    sites = []
    for i in range(30):
        _, layer, _, _, inputs = probe.pages._case(8, True, i % 2, torch.float16, "cpu", seed=1000 + i)
        layer.out_proj = probe._Projection(i % 8, "cpu", _sum)
        sites.append((layer, inputs))
    with ExitStack() as stack:
        op.install(stack, [layer for layer, _ in sites])
        prior = None
        for prompt, n, resume in ((3, 2, 1), (5, 1, 1), (3, 2, 1)):
            for fresh in (True, False):
                for i, (layer, inputs) in enumerate(sites):
                    slots = (2,) if fresh else (2, 4)
                    core = probe.pages.forward(
                        gdn, layer, inputs(prompt if fresh else n), slots, resume, fresh=fresh
                    )
                    out, bias = layer.out_proj.forward(core.flatten(1))
                    assert bias is None and torch.equal(out, layer.out_proj.expected)
                    if i == 28:
                        with pytest.raises(RuntimeError, match="site coverage"):
                            op.stats()
            stats = op.stats()
            reports = [(i, {"ri_fused_gdn_tail": dict(stats)}) for i in range(8)]
            prior = fast.validate_reports(reports, 8, {"ri_fused_gdn_tail": paths}, True, prior, prompt_rows=prompt)
        assert stats["graphs"] == 60 and stats["descriptors"] == 90
        assert stats["calls"] == 90 and stats["rows"] == 150 and stats["raw_checks"] == 300
        assert len(lab.lib.saved) == 180 and lab.lib.steps == 300
        assert lab.opened == 60 and not lab.closed
    assert lab.closed == 60 and not op.graphs


@pytest.mark.parametrize("fault", ["duplicate", "skip", "resume", "span"])
def test_stop_before_mismatched_next_layer(monkeypatch, fault):
    gdn = load_overlay("attention/gdn_910a.py")
    lab = Lab(monkeypatch, gdn)
    op = _op(lab)
    sites = [_case() for _ in range(3)]
    with ExitStack() as stack:
        op.install(stack, [layer for _, _, layer, _ in sites])
        _, _, layer, inputs = sites[0]
        core = probe.pages.forward(gdn, layer, inputs(2), (2, 5), 1)
        layer.out_proj.forward(core.flatten(1))
        _, raw, layer, inputs = sites[{"duplicate": 0, "skip": 2}.get(fault, 1)]
        before = raw.clone()
        with pytest.raises(RuntimeError, match="staging failed"):
            probe.pages.forward(
                gdn, layer, inputs(1 if fault == "span" else 2), (2, 5), 2 if fault == "resume" else 1
            )
        assert torch.equal(raw, before) and op.closed and op.calls == 1 and lab.closed == 1


def test_local_install_preflight_does_not_credit_live_rows(monkeypatch):
    gdn = load_overlay("attention/gdn_910a.py")
    driver = _driver(gdn, _CpuLib())
    monkeypatch.setattr(fused.native, "load", lambda *args: driver)
    monkeypatch.setattr(driver.fused, "_gdn_module", lambda: gdn)
    assert fused.load(gdn, "gdn.so") is driver
    assert driver.eager.verified and driver.eager.verify_metrics["passed"]
    assert driver.eager.stats()["fused_tokens"] == driver.eager.stats()["calls"] == 0
    assert gdn._fused_ssm is None and not driver.lib.saved


def _reports(spec, *, second=False):
    stats = probe._expected(spec)
    for field in ("reference_sums", "pool_checks"):
        stats.pop(field)
    totals = {k: v * 30 for k, v in stats.items()}
    if second:
        totals["prefill_rows"] += 60
        for k in set(totals) - {"sites", "graphs", "descriptors"}:
            totals[k] *= 2
    return [
        (i, {"ri_fused_gdn_tail": dict(totals, max_abs_raw=i * 1e-7, max_abs_prefix=i * 1e-8)}) for i in range(8)
    ]


@pytest.mark.parametrize("spec", [True, False])
def test_counts_all_sites_and_local_differences(paths, spec):
    validate = partial(fast.validate_reports, tp=8, options={"ri_fused_gdn_tail": paths}, verify=True)
    prior = validate(_reports(spec), prompt_rows=3)
    reports = _reports(spec, second=True)
    validate(reports, prompt_rows=7, previous=prior)
    with pytest.raises(RuntimeError):
        validate(reports, prompt_rows=5, previous=prior)
    for field in reports[0][1]["ri_fused_gdn_tail"]:
        broken = _reports(spec, second=True)
        broken[7][1]["ri_fused_gdn_tail"][field] = float("nan") if field.startswith("max_abs") else -1
        with pytest.raises(RuntimeError):
            validate(broken, prompt_rows=7, previous=prior)
    for key in ("descriptors", "eager_rows", "eager_segments", "replays", "raw_checks", "graphs", "projections"):
        broken = _reports(spec, second=True)
        for _, reply in broken:
            reply["ri_fused_gdn_tail"][key] -= 1
        with pytest.raises(RuntimeError):
            validate(broken, prompt_rows=7, previous=prior)


@pytest.mark.parametrize(
    "fault", [None, "cards", "launcher", "dso", "queue", "missing", "count", "max", "nan", "rank"]
)
def test_probe_cli_and_aggregate(paths, monkeypatch, capsys, fault):
    def spawn(fn, args, nprocs, join):
        assert fault not in ("launcher", "cards", "dso", "queue")
        folder, cfg = args
        assert fn is probe._worker and nprocs == 8 and join and (cfg.pages, cfg.gdn) == paths
        for rank in range(8):
            results = {
                name: dict(probe._expected(spec), max_abs_raw=rank * 1e-7, max_abs_prefix=rank * 1e-8)
                for name, (spec, _, _) in probe._CASES.items()
            }
            item = results["mtp_ds_16"]
            if rank == 6:
                if fault == "missing":
                    del results["ar_sd_32"]
                if fault == "count":
                    item["raw_checks"] -= 1
                if fault == "max":
                    item["max_abs_raw"] = 3e-5
                if fault == "nan":
                    item["max_abs_prefix"] = float("nan")
            report = dict(rank=0 if fault == "rank" else rank, cases=results)
            (folder / f"rank-{rank}.json").write_text(json.dumps(report))

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    args = ["--pages", paths[0], "--gdn", paths[0] if fault == "dso" else paths[1]]
    if fault == "cards":
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    if fault == "launcher":
        monkeypatch.setenv("RANK", "0")
    if fault == "queue":
        monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    if fault:
        with pytest.raises(SystemExit if fault in ("launcher", "cards", "dso", "queue") else RuntimeError):
            probe.main(args)
        assert "RI_FUSED_TAIL_TP8_OK" not in capsys.readouterr().out
    else:
        probe.main(args)
        tag, msg = capsys.readouterr().out.split(" ", 1)
        result = json.loads(msg)
        assert tag == "RI_FUSED_TAIL_TP8_OK" and result["world"] == 8 and len(result["cases"]) == 8
        totals = result["synthetic_per_rank"]
        assert totals["calls"] == 56 and totals["rows"] == 76 and totals["pool_checks"] == 64
        assert totals["raw_checks"] == 152 and totals["second_column"] == 12 and totals["remaps"] == 36
        assert result["max_abs_raw"] == 7e-7


@pytest.mark.parametrize("fault", [None, "votes", "sums", "destroy", "case"])
def test_device_worker_checks_submissions_and_releases_before_success(tmp_path, paths, monkeypatch, fault):
    gdn = load_overlay("attention/gdn_910a.py")
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention", NS(gdn_910a=gdn))
    monkeypatch.setattr(probe.pages, "library", lambda path: Native)
    monkeypatch.setattr(fused, "load", lambda module, path: _driver(module, _CpuLib()))
    result = tmp_path / "rank-2.json"
    trace = []

    @contextmanager
    def domains(rank, directory, home):
        assert rank == 2 and directory == home == tmp_path
        try:
            yield "cpu", NS(calls=5), NS(votes=0)
        finally:
            assert not result.exists()
            trace.append("closed")
            if fault == "destroy":
                raise RuntimeError("destroy")

    def case(module, lib, driver, rank, device, reduce, eager, agree, spec, ds, dtype):
        assert module is driver.gdn is gdn and rank == 2 and device == "cpu" and lib is Native
        if fault == "case":
            raise RuntimeError("case")
        reduce.calls += 2 * (1 + int(spec)) - int(fault == "sums")
        agree.votes += 58 - int(fault == "votes")
        return dict(probe._expected(spec), max_abs_raw=0, max_abs_prefix=0)

    monkeypatch.setattr(probe.tp8, "domains", domains)
    monkeypatch.setattr(probe, "_case", case)
    run = partial(probe._worker, 2, tmp_path, NS(home=tmp_path, pages=paths[0], gdn=paths[1]))
    if fault:
        with pytest.raises(RuntimeError, match="Unexpected fused tail" if fault in ("sums", "votes") else fault):
            run()
        assert not result.exists()
    else:
        run()
        assert json.loads(result.read_bytes())["cases"].keys() == probe._CASES.keys()
    assert trace == ["closed"]
