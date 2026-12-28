# SPDX-License-Identifier: Apache-2.0
"""GDN live-page transactions against the upstream eager path, without ACL."""

import argparse
import copy
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

from tools import fast_worker_910a as fast
from tools import probe_live_gdn_910a
from tools import ri_decode_910a as ri


@pytest.fixture
def gdn():
    return load_overlay("attention/gdn_910a.py")


def example(tp, spec, dim_first=False, seed=67):
    heads, width = 32 // tp, 8192 // tp
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.1).half()

    conv = rand(7, 3 + int(spec), width)
    if dim_first:
        conv = conv.transpose(1, 2).contiguous()
    states = rand(7, heads, 128, 128).float()
    layer = NS(
        num_k_heads=16,
        num_v_heads=32,
        tp_size=tp,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        conv1d=NS(weight=rand(width, 1, 4), bias=None),
        activation="silu",
        A_log=rand(heads).float(),
        dt_bias=rand(heads),
        num_spec=int(spec),
        kv_cache=(conv, states),
        norm=NS(group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6, weight=rand(128)),
    )
    return layer, rand


def step(gdn, layer, slots, n, resume, operands):
    spec = len(slots) == 2
    md = NS(
        num_actual_tokens=n,
        checkpoint=None,
        num_prefills=0,
        num_decodes=int(not spec),
        num_spec_decodes=int(spec),
        num_spec_decode_tokens=n if spec else 0,
        non_spec_query_start_loc=torch.tensor([0, n]),
        non_spec_state_indices_tensor=torch.tensor(slots),
        spec_state_indices_tensor=torch.tensor([slots]) if spec else None,
        spec_query_start_loc=torch.tensor([0, n]) if spec else None,
        num_accepted_tokens=torch.tensor([resume]),
    )
    x, b, a, z = operands
    output = torch.full_like(z, float("nan"))
    gdn.forward_core_910a(layer, x, b, a, output, z=z, metadata=md)
    return output


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("dim_first", [False, True])
def test_live_commit_follows_current_pages_and_layer_weights(gdn, tp, spec, dim_first):
    graph = ri.LiveGdn(gdn, verify=True, record=lambda region: nullcontext(region.compute))
    layers = [example(tp, spec, dim_first, i) for i in (10, 21)]
    reference = [copy.deepcopy(layer) for layer, _ in layers]
    for layer, _ in layers:
        layer._ri_recurrent_910a = partial(graph, layer)
    schedule = [((5, 2), 2, 1), ((3, 6), 2, 2), ((5, 2), 1, 2), ((3, 6), 2, 1), ((5, 2), 2, 1)]
    addresses = {}
    for slots, n, resume in schedule:
        if not spec:
            slots, n, resume = slots[:1], 1, 1
        for (layer, rand), expected in zip(layers, reference, strict=True):
            heads, width = 32 // tp, 8192 // tp
            rows = rand(n, width + 128)[:, :width]
            inputs = rows, *rand(n, heads * 2).chunk(2, -1), rand(n, heads, 128)
            result = step(gdn, layer, slots, n, resume, inputs)
            target = step(gdn, expected, slots, n, resume, inputs)
            assert ri._bitwise_equal(result, target)
            for actual, ref in zip(layer.kv_cache, expected.kv_cache, strict=True):
                assert ri._bitwise_equal(actual, ref)
            region = graph.graphs[n][0]
            ptrs = [v.data_ptr() for v in region.inputs]
            assert addresses.setdefault(n, ptrs) == ptrs
            assert not set(ptrs) & {v.data_ptr() for v in (*inputs, *layer.kv_cache)}
    assert graph.stats() == dict(
        calls=10,
        checked=10,
        rows=18 if spec else 10,
        second_column=4 if spec else 0,
        sites=2,
        shapes=[1, 2] if spec else [1],
    )
    graph.close()
    graph.close()
    with pytest.raises(RuntimeError, match="Inactive"):
        step(gdn, layer, slots, n, resume, inputs)


def test_corruption_aborts_without_publishing_either_column(gdn):
    destroyed = []

    @contextmanager
    def bad(region):
        def play():
            region.compute()
            region.states[1][0, 0, 0] += 1

        try:
            yield play
        finally:
            destroyed.append(True)

    layer, rand = example(8, True)
    before = copy.deepcopy(layer.kv_cache)
    graph = ri.LiveGdn(gdn, record=bad)
    layer._ri_recurrent_910a = partial(graph, layer)
    inputs = rand(2, 1024), rand(2, 4), rand(2, 4), rand(2, 4, 128)
    with pytest.raises(AssertionError, match="before page commit"):
        step(gdn, layer, (1, 4), 2, 2, inputs)
    assert not graph.stats()["calls"]
    assert graph.closed and not graph.graphs
    assert all(ri._bitwise_equal(a, b) for a, b in zip(before, layer.kv_cache, strict=True))
    graph.close()
    assert destroyed == [True]


def test_fresh_prefill_is_not_replayed(gdn):
    layer, rand = example(8, False)
    layer._ri_recurrent_910a = lambda *args, **kw: pytest.fail("fresh prefill must not inspect the old owner")
    conv, state = (buf[3].fill_(float("nan")) for buf in layer.kv_cache)
    value = gdn._recurrent(layer, conv, state, rand(1, 1024), rand(1, 4), rand(1, 4), False)
    assert all(t.isfinite().all() for t in (value, conv, state))


def test_keep_ri_temporaries_alive():
    x = torch.tensor([2, 7, 5])
    with ri._KeepOutputs() as keep:
        largest, index = torch.topk(x, 2)
    assert {t.data_ptr() for t in keep.tensors} >= {largest.data_ptr(), index.data_ptr()}


def test_stream_guard_precedes_staging(monkeypatch):
    operand = torch.zeros(4)
    ws = ri._Region.__new__(ri._Region)
    ws.inputs = (operand,)
    ws.device = NS(type="npu", index=1)
    state = NS(device=1, handle=12)
    npu = NS(current_device=lambda: state.device, current_stream=lambda d: NS(npu_stream=state.handle))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    ws.bind_stream()
    ws.bind_stream()  # different Python wrapper, same ACL stream
    state.handle = 13
    with pytest.raises(RuntimeError, match="stream changed"):
        ws.stage((torch.ones(4),))
    state.device = 2
    with pytest.raises(RuntimeError, match="device changed"):
        ws.stage((torch.ones(4),))
    assert not operand.any()


@pytest.mark.parametrize("tp", [4, 8])
def test_device_probe_on_cpu_with_injected_record(gdn, tp):
    factory = partial(ri.LiveGdn, record=lambda region: nullcontext(region.compute))
    result = probe_live_gdn_910a.verify(gdn, tp, "cpu", factory=factory)
    assert result["calls"] == result["checked"] == 10


def config(*flags):
    parser = argparse.ArgumentParser()
    fast.add_options(parser)
    args = parser.parse_args(flags)
    for key in ("trace", "trace_steps", "trace_prefill", "pd_role", "pd_dir", "int8_head", "int8_moe"):
        setattr(args, key, None)
    vars(args).update(real=True, init_only=False, kv_cache_mib=256, max_tokens=4, mtp=False, tp_size=4)
    return args


def test_acceleration_requires_explicit_isolated_execution(monkeypatch, tmp_path):
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    assert fast.configuration(config()) is None
    with pytest.raises(ValueError, match="TASK_QUEUE_ENABLE"):
        fast.configuration(config("--ri-gdn"))
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    with pytest.raises(ValueError, match="needs an acceleration"):
        fast.configuration(config("--check-fast"))
    with pytest.raises(ValueError, match="alternative"):
        fast.configuration(config("--ri-gdn", "--fused-gdn", "ignored"))
    with pytest.raises(ValueError, match="trusted local"):
        fast.configuration(config("--fused-moe", "nonexistent.so"))
    path = tmp_path / "lib.so"
    path.touch()
    with pytest.raises(ValueError, match="alternative expert"):
        fast.configuration(config("--ri-experts", str(path), "--fused-moe", str(path)))
    assert fast.configuration(config("--ri-experts", str(path), "--ri-qsa")) == {
        "ri_experts": str(path),
        "ri_qsa": True,
    }
    with pytest.raises(ValueError, match="build directory"):
        fast.configuration(config("--tbe-fa", str(path)))
    options = config("--fused-hc", str(path), "--ri-gdn")
    assert fast.configuration(options) == {"hc": str(path), "ri_gdn": True}
    for flag in ("trace_steps", "int8_head", "trace", "int8_moe", "pd_dir", "pd_role", "trace_prefill"):
        setattr(options, flag, "conflict")
        with pytest.raises(ValueError, match="without traces"):
            fast.configuration(options)
        setattr(options, flag, None)


def test_reports_require_actual_progress_and_checks_on_all_ranks():
    samples = [(i, {"ri_gdn": dict(calls=30, checked=30, sites=30, shapes=[1])}) for i in range(4)]
    check = partial(fast.validate_reports, tp=4, options={"ri_gdn": True}, verify=True)
    previous = check(samples)
    with pytest.raises(RuntimeError, match="progress"):
        check(samples, previous=previous)
    with pytest.raises(RuntimeError, match="Incomplete acceleration"):
        check(samples[:-1])
    samples[-1][1]["ri_gdn"]["checked"] = 29
    with pytest.raises(RuntimeError, match="coverage"):
        check(samples)


def test_worker_install_partial_failure_restores_overrides(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    events = []
    hc = NS(install=lambda *a, **kw: events.append("enabled"), uninstall=lambda: events.append("disabled"))
    monkeypatch.setitem(sys.modules, fast._LIBRARIES["hc"], hc)
    monkeypatch.setitem(sys.modules, fast._LIBRARIES["moe"], None)
    worker = fast.FastWorker()
    worker.rank = 3
    with pytest.raises(ImportError):
        worker.install_fast_910a({"hc": "hc.so", "moe": "moe.so"}, True)
    worker.destroy_worker_extension()
    assert events == ["enabled", "disabled"]
    assert worker.install_fast_910a({"hc": "hc.so"}, False) == 3
    with pytest.raises(RuntimeError, match="already"):
        worker.install_fast_910a({"hc": "hc.so"}, False)
    assert worker.release_fast_910a() == 3
    worker.destroy_worker_extension()
    assert events == ["enabled", "disabled"] * 2


@pytest.mark.parametrize("fail_at", ["installation", "generation", "release", "both", None])
def test_probe_session_releases_workers_on_any_failure(fail_at):
    actions = []

    def rpc(name, args=None):
        actions.append(name)
        if name == "install_fast_910a":
            assert args == ({"ri_gdn": True}, False)
            return [1] if fail_at == "installation" else [1, 0]
        if fail_at == "both":
            raise RuntimeError("engine unavailable")
        return [0] if fail_at == "release" else [0, 1]

    match = "generation" if fail_at == "both" else fail_at
    with pytest.raises(RuntimeError, match=match) if fail_at else nullcontext():
        with fast.session(NS(collective_rpc=rpc), {"ri_gdn": True}, 2, False):
            if fail_at in ("generation", "both"):
                raise RuntimeError("generation failed")
    assert actions == ["install_fast_910a", "release_fast_910a"]
