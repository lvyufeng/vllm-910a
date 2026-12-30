# SPDX-License-Identifier: Apache-2.0
"""CPU model of the single-stream 0.36 shared/routed/TP/HC call order."""

import ctypes as ct
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from test_fast_paths import options
from test_fused_hc import _Function, _half
from test_live_int8_ri import FakeExperts, _case, _expected, _record_guard
from test_ri_bridge import Runner, _bridge, _inputs
from test_ri_native_bridge import rig as native_rig  # noqa: F401
from tools import fast_worker_910a as fast
from tools import ri_joined_bridge_910a as joined


class _Shared:
    multistream_overlap = False

    def __init__(self):
        self.calls = 0

    def parallel_mode(self):
        return NS(name="TENSOR_PARALLEL")

    def prepare_input_before_routed(self, hidden_states):
        return NS(hidden_states=hidden_states, is_gathered=False, ready_event=None)

    def forward(self, prepared_input, milestones, defer_output_wait=False):
        assert not defer_output_wait
        self.calls += 1
        return prepared_input.hidden_states * 0.25


class _Runner(Runner):
    routed_input_transform = routed_output_transform = None
    routed_scaling_factor = 1
    is_internal_router = True
    _shared_gate_add_enabled = _megamoe_shared_expert_fused = False

    def __init__(self, name, reader):
        super().__init__(name)
        self.moe_config = NS(
            tp_group=NS(world_size=8), is_sequence_parallel=False, dp_size=1, pcp_size=1, hidden_dim=2048
        )
        self.ascend_shared_experts = _Shared()
        self.routed_experts = NS(use_ep=False, quant_method=NS(apply=None))
        self.routed_experts.quant_method.apply = joined.int8._RoutedCall(self.routed_experts, reader, NS)
        self.merges = 0

    def _maybe_fused_muls_add(self, shared_output, fused_output, *, defer_add_input=None):
        assert defer_add_input is None
        self.merges += 1
        return shared_output + fused_output


class _Moe:
    def __init__(self):
        self.moe_record_bytes = _Function(lambda: 512)
        self.moe_record = _Function(self.submit)
        self.rc = 0
        self.calls = []

    def submit(self, command, size, n, width, pointers, count, stream):
        assert size == ct.sizeof(command) == 512 and n in (1, 2) and width == 64
        assert count == len(pointers) == 17 and all(p and not p % 32 for p in pointers)
        self.calls.append((ct.addressof(command), stream, tuple(pointers)))
        if self.rc:
            return self.rc
        self.compute(pointers, n)
        return 0

    @staticmethod
    def compute(p, n):
        x = _half(p[0], n * 2048).view(n, 2048)
        ids = torch.frombuffer((ct.c_int32 * (n * 8)).from_address(p[1]), dtype=torch.int32).view(n, 8)
        weights = _half(p[2], n * 8).view(n, 8)
        assert 0 <= ids.min() <= ids.max() < 256 and weights.isfinite().all()
        _half(p[12], n * 2048).view_as(x).copy_(_expected(x, ids, weights))


@contextmanager
def _record(rig, region, *, before_capture=None):
    region.execution = NS(npu_stream=88)
    region.compute()
    if before_capture is not None:
        if rig.corrupt == "warmup_route":
            region.graph.ids[0, 0] ^= 1
        before_capture()
    region.capture_stream = NS(npu_stream=95)
    rig.stream.npu_stream = 95
    try:
        region.compute()
    finally:
        rig.stream.npu_stream = 88
    if rig.corrupt == "capture_error":
        raise RuntimeError("expert capture failed after private sum")
    if rig.corrupt == "capture_extent":
        region.graph.params[0][0] += 1
    # Hold a snapshot of the recorded pointers. Replaying must never consult
    # a later eager call or a new pointer table to obtain the correct result.
    args = tuple(region.expert.pointers)
    assert args == tuple(t.data_ptr() for t in region.expert.args)
    assert not set(args[7:12]) & {t.data_ptr() for t in region.graph.scratch}

    def replay():
        assert rig.stream.npu_stream == 88
        rig.replays += 1
        _Moe.compute(args, region.n)
        torch.add(region.inputs[0], region.graph.out, out=region.local)
        region.outputs[0].copy_(region.reduce(region.local))
        region.scale.copy_(region.weight)
        assert rig.lib._combine(4 * region.n, *region.pointers, 95) == 0
        fields = dict(
            routed=region.graph.out,
            shared=region.inputs[0],
            local=region.local,
            sum=region.outputs[0],
            residual=region.outputs[1],
            norm=region.outputs[2],
        )
        if rig.corrupt in fields:
            fields[rig.corrupt][0, 0] += 1

    try:
        yield replay
    finally:
        if hasattr(region.graph.op, "routes"):
            assert not region.graph.op.routes.closed
        rig.released += 1


@contextmanager
def _standalone(graph):
    assert graph.n >= 3
    yield lambda: graph.out.copy_(_expected(graph.x, graph.ids, graph.weights))


@pytest.fixture
def lab(native_rig, monkeypatch):  # noqa: F811
    npu = torch.npu
    npu.current_device = lambda: None
    npu.is_current_stream_capturing = lambda: False
    return NS(**vars(native_rig), moe=_Moe(), replays=0, released=0, corrupt=None)


def _make(stack, lab, verify=True, draft=True):
    base = _bridge(verify, draft=draft)
    links, readers = [], []
    for source, old, receiver, is_draft in base.links:
        op = FakeExperts()
        op.lib = lab.moe
        op.stream = lab.stream
        op.routes = joined.int8.DeviceRoutes(op.device, record=_record_guard)
        stack.callback(op.routes.close)
        reader = joined.int8.ExpertReplay(op, verify, record=_standalone, routes=op.routes)
        stack.callback(reader.close)
        runner = _Runner(old.layer_name, reader)
        base.context().no_compile_layers[old.layer_name] = runner
        readers.append(reader)
        links.append(joined.bridge.Link(source, runner, receiver, is_draft))
    eager, oracle = joined.native.runtimes(lab.mod, lab.path, verify)
    return joined.JoinedBridge(
        base.hc,
        links,
        verify,
        base.reduce,
        base.context,
        base.agree,
        eager=eager,
        oracle=oracle,
        readers=readers,
        milestones=NS,
        record=partial(_record, lab),
    )


def _step(op, index, n, seed, fault=None):
    source, runner, receiver, _ = op.links[index]
    shared = runner.ascend_shared_experts
    routed = runner.routed_experts
    x, w, ids = _case(n, seed)
    hidden, prev, inj = _inputs(n, seed)
    source.combine_and_mix(hidden, prev, inj)
    prepared = shared.prepare_input_before_routed(x)
    if fault == "id":
        ids[-1, 7] = 256
    if fault == "activation":
        x = x.clone()
    if fault == "context":
        op.context().no_compile_layers[runner.layer_name] = object()
    a = routed.quant_method.apply(layer=routed, x=x, topk_ids=ids, topk_weights=w.float()).routed_out
    assert torch.equal(a, _expected(x, ids, w))
    milestones = NS(router_output_ready=object() if fault == "event" else None)
    b = shared.forward(prepared, milestones, defer_output_wait=False)
    assert torch.equal(b, x * 0.25)
    if fault == "reuse":
        shared.forward(prepared, milestones)
    if fault == "shared":
        b = b.clone()
    if fault == "routed":
        a = a.clone()
    if fault == "mutate_routed":
        a[0, 0] += 1
    if fault == "mutate_shared":
        b[0, 0] += 1
    local = runner._maybe_fused_muls_add(b, a.view_as(a), defer_add_input=None)
    if fault not in ("mutate_shared", "mutate_routed"):
        assert torch.equal(local, b + a)
    if fault == "local":
        local = local.clone()
    if fault == "mutate_local":
        local[0, 0] += 1
    actual = runner._maybe_reduce_final_output(local, 2048, False)
    assert actual.data_ptr() == local.data_ptr() and torch.equal(actual, (b + a) * 4)
    weight = receiver.hc_norm.weight
    if n <= 2:
        with pytest.raises(RuntimeError, match="Unconsumed"):
            op.stats()
    norms = op.hc.hc_combine_norm(hidden, actual.view(n, -1), inj, weight, 1e-6, 4)
    ref = op.hc._hc_combine_norm(hidden, (b + a) * 4, inj, weight, 1e-6, 4)
    for v, r in zip(norms, ref, strict=True):
        torch.testing.assert_close(v, r, atol=0.01, rtol=0.01)
    return a, b, local, *norms


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("draft", [True, False])
def test_joined_dynamic_inputs_abi_and_lifetimes(lab, verify, draft):
    with ExitStack() as stack:
        op = _make(stack, lab, verify, draft)
        op.install(stack)
        saved = []
        for j, n in enumerate((5, 1, 2, 2, 1)):
            for i, link in enumerate(op.links):
                values = _step(op, i, n, 100 * i + j)
                saved.extend((v, v.clone()) for v in values)
                assert link.runner.ascend_shared_experts.calls == j + 1
        assert all(torch.equal(got, want) for got, want in saved)
        sites = 1 + int(draft)
        stats = op.stats()
        assert stats["calls"] == stats["joined"] == lab.replays == sites * 4
        assert stats["graphs"] == sites * 2 and stats["handoff_checks"] == sites * 4 * verify
        assert stats["verify_calls"] == sites * (4 if verify else 2)
        assert stats["draft_calls"] == 4 * draft and stats["prefills"] == sites
        for site in op.sites:
            checks = 5 if verify else 3
            assert site.owner.merges == site.owner.eager == checks
            assert site.reader.op.calls == site.reader.checked == site.reader.routes.audits == checks
            assert site.reader.routes.calls == site.reader.calls == 5
            assert site.reader.graphs[1].replay is None and site.reader.graphs[2].replay is None
            assert site.reader.graphs[5].replay is not None
        calls = lab.moe.calls
        assert len({cmd for cmd, _, _ in calls}) == len(calls) == sites * 4
        for warm, capture in zip(calls[::2], calls[1::2], strict=True):
            assert (warm[1], capture[1]) == (88, 95) and warm[2] == capture[2]
    assert lab.released == sites * 2 and op.hc._hook is None and not op.graphs
    for site in op.sites:
        assert site.reader.join is None and site.reader.closed and site.reader.routes.closed
        assert "forward" not in vars(site.shared) and "prepare_input_before_routed" not in vars(site.shared)
        assert "_maybe_fused_muls_add" not in vars(site.owner)


@pytest.mark.parametrize("fault", ["routed", "shared", "local", "sum", "residual", "norm", "peer"])
def test_mismatch_blocks_the_first_result_even_in_timing_mode(lab, fault):
    with ExitStack() as stack:
        op = _make(stack, lab, verify=False)
        op.install(stack)
        lab.corrupt = fault
        votes = []
        op.agree = lambda errors: votes.append(errors) or ({2: ["local"]} if fault == "peer" else {})
        with pytest.raises(RuntimeError, match="differs from the original"):
            _step(op, 0, 2, 4)
        assert len(votes) == 1 and bool(votes[0]) == (fault != "peer")
        assert not op.graphs and not op.checked and op.ready is None and op.joins == 0
        assert not op.sites[0].reader.calls


@pytest.mark.parametrize(
    "fault,match",
    [
        ("id", "Invalid INT8"),
        ("activation", "dispatch"),
        ("context", "dispatch"),
        ("event", "consumer"),
        ("reuse", "Out-of-order"),
        ("shared", "at merge"),
        ("routed", "at merge"),
        ("local", "local shard"),
        ("mutate_shared", "after finalize"),
        ("mutate_routed", "after finalize"),
        ("mutate_local", "after finalize"),
        ("launch", "moe_record failed"),
        ("size", "descriptor size"),
        ("overlap", "single-stream"),
    ],
)
def test_rejects_wrong_handoff_or_native_launch(lab, fault, match):
    with ExitStack() as stack:
        op = _make(stack, lab)
        op.install(stack)
        if fault == "launch":
            lab.moe.rc = -7
        if fault == "size":
            lab.moe.moe_record_bytes = _Function(lambda: 0)
        if fault == "overlap":
            op.sites[0].shared.multistream_overlap = True
        with pytest.raises((ValueError, RuntimeError), match=match):
            _step(op, 0, 2, 25, fault)
        assert op.ready is None and not op.joins
        if fault in ("id", "overlap", "activation", "context"):
            assert not lab.moe.calls and not op.sites[0].shared.calls


@pytest.mark.parametrize("field", ["local", "scratch", "packed", "weight", "routes"])
def test_rejects_rebound_graph_operands_before_replay(lab, field):
    with ExitStack() as stack:
        op = _make(stack, lab, verify=False)
        op.install(stack)
        _step(op, 0, 2, 5)
        region, _ = op.graphs[0, 2]
        if field == "local":
            region.local = region.local.clone()
        if field == "scratch":
            region.expert.scratch[0].data = region.expert.scratch[0].clone()
        if field == "packed":
            region.graph.op.packed[0].data = region.graph.op.packed[0].clone()
        if field == "weight":
            op.links[0].receiver.hc_norm.weight = region.weight.clone()
        if field == "routes":
            region.graph.ids.data = region.graph.ids.clone()
        with pytest.raises(RuntimeError, match="storage changed|affine"):
            _step(op, 0, 2, 6)
        assert lab.replays == op.joins == 1 and op.ready is None


def test_install_rolls_back_if_second_site_has_foreign_hook(lab):
    marker = object()
    with pytest.raises(ValueError, match="override"), ExitStack() as stack:
        op = _make(stack, lab)
        op.sites[1].shared.forward = marker
        op.install(stack)
    assert op.sites[1].shared.forward is marker
    assert op.hc._hook is None and all(site.reader.join is None for site in op.sites)
    assert all("_maybe_reduce_final_output" not in vars(site.owner) for site in op.sites)


@pytest.mark.parametrize("bad", [None, "local", "routed", "residual"])
def test_single_shard_preflight(lab, bad, monkeypatch):
    from tools import probe_fused_hc_910a, probe_ri_int8_910a, ri_decode_910a

    monkeypatch.setattr(probe_fused_hc_910a, "_modules", lambda: (lab.mod, lab.mod.hc_910a))
    monkeypatch.setattr(ri_decode_910a, "_record", partial(_record, lab))
    monkeypatch.setattr(joined.int8, "_record", _record_guard)
    op = FakeExperts()
    op.lib, op.stream = lab.moe, lab.stream
    lab.corrupt = bad
    if bad:
        with pytest.raises(RuntimeError, match="differs from the original"):
            probe_ri_int8_910a.check_joined(op, lab.path)
        assert lab.released == 1
    else:
        stats = probe_ri_int8_910a.check_joined(op, lab.path)
        assert stats["graphs"] == lab.released == 2
        assert stats["checks"] == lab.replays == op.calls == 10
        assert stats["rows"] == 15 and stats["max_abs"] < 0.02


@pytest.mark.parametrize("draft", [True, False])
def test_opt_in_install_order_and_cross_checks(tmp_path, monkeypatch, draft):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    files = [tmp_path / k for k in ("moe.so", "head.so", "hc.so")]
    for f in files:
        f.touch()
    w8 = ["--ri-int8", str(files[0]), str(files[1])]
    hc = ["--ri-fused-bridge", str(files[2])]
    flag = "--ri-join-experts"
    for incomplete in ([], w8, hc, [*w8, *hc], [*w8, "--ri-device-routes"]):
        with pytest.raises(ValueError, match="requires"):
            fast.configuration(options(flag, *incomplete))
    args = options(flag, *w8, *hc, "--ri-device-routes")
    args.mtp, args.interleave_ids = draft, None
    with pytest.raises(ValueError, match="--check-fast"):
        fast.configuration(args)
    args.check_fast = True
    config = fast.configuration(args)
    expert = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    name = "ri_joined_bridge"
    assert set(config) == {expert, name}
    worker = fast.FastWorker()
    worker.rank, worker.model_runner = 0, NS(speculator=object() if draft else None)
    history, live = [], object()

    def install(stack, runner, left, right, verify, *, device_routes):
        assert device_routes and verify and (left, right) == tuple(map(str, files[:2]))
        stack.callback(history.append, "close-int8")
        history.append("int8")
        return live

    def attach(stack, runner, verify, path, op):
        assert op is live and verify and path == str(files[2])
        stack.callback(history.append, "close-bridge")
        history.append("bridge")
        return object()

    monkeypatch.setitem(sys.modules, "ri_int8_910a", NS(attach=install, attach_mtp=install))
    monkeypatch.setitem(sys.modules, "ri_joined_bridge_910a", NS(attach=attach))
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    with pytest.raises(ValueError, match="matching INT8"):
        worker.install_fast_910a({name: config[name]}, True)
    with pytest.raises(ValueError, match="--check-fast"):
        worker.install_fast_910a(config, False)
    with pytest.raises(ValueError, match="--check-fast"):
        joined.attach(None, None, False, None, None)
    with pytest.raises(ValueError, match="conflicting"):
        worker.install_fast_910a(dict(config, hc="other.so"), True)
    worker.install_fast_910a({name: config[name], expert: config[expert]}, True)
    worker.release_fast_910a()
    assert history == ["int8", "bridge", "close-bridge", "close-int8"]
    calls = 195 + 5 * draft
    stats = dict(
        calls=calls,
        joined=calls,
        handoff_checks=calls,
        sites=39 + draft,
        prefills=39 + draft,
        draft_calls=5 * draft,
    )
    report = {expert: {"calls": 240, "draft_calls": 6 * draft}}
    assert fast._joined_coverage(stats, report, draft)
    for key in ("handoff_checks", "joined", "draft_calls"):
        assert not fast._joined_coverage(dict(stats, **{key: stats[key] + 1}), report, draft)
    assert not fast._joined_coverage(stats, {}, draft)
