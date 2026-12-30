# SPDX-License-Identifier: Apache-2.0
"""Exercise private W8A8 pair replay with one shared live route bank."""

import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from test_fast_paths import options
from test_live_int8_ri import FakeExperts, _expected, _record_guard
from test_ri_joined_bridge import _Moe
from test_ri_pair_cuts import _MLP, _control, _step
from tools import fast_worker_910a as fast
from tools import ri_pair_int8_910a as pair


class _Int8MLP(_MLP):
    def __init__(self, index, reader):
        super().__init__()
        self.index = index
        layer = self.experts.routed_experts = NS(quant_method=NS(apply=None))
        layer.quant_method.apply = pair.int8._RoutedCall(layer, reader, NS)
        self.fault = None

    def forward(self, x):
        self.calls += 1
        layer = self.experts.routed_experts
        n = len(x)
        ids = torch.arange(n * 8, dtype=torch.int32).view(n, 8) + 60 * self.index + self.calls
        weights = torch.arange(8).float().expand(n, -1).softmax(-1)
        if self.index:
            weights = weights.flip(-1)
        self.last = ids.clone(), weights.half()
        result = layer.quant_method.apply(layer, x, weights, ids).routed_out
        if self.fault == "repeat":
            result = layer.quant_method.apply(layer, x, weights, ids).routed_out
        if self.fault == "routed":
            result.add_(1)
        graph = layer.quant_method.apply.graph.graphs[n]
        if self.fault == "id":
            graph.ids[-1, -1] = 256
        if self.fault == "weight":
            graph.weights[0, 0] = float("inf")
        if self.fault == "input":
            graph.x.fill_(0)
        return self.experts._maybe_fused_muls_add(x * 0.25, result).mul_(2)


@contextmanager
def _live(graph):
    def replay():
        graph.out.copy_(_expected(graph.x, graph.ids, graph.weights))

    yield replay


@contextmanager
def _record(stream, region, fault=None, *, before_capture=None):
    # Drive the two ABI submissions separately. Re-evaluate the torch body
    # on CPU for each replay, but execute the two native calls only through
    # the pointer tables saved during capture, never from the live reader.
    region.execution = NS(npu_stream=70)
    region.compute()
    if before_capture is not None:
        before_capture()
    region.capture_stream = NS(npu_stream=80)
    stream.npu_stream = 80
    try:
        region.compute()
    finally:
        stream.npu_stream = 70
    fixed = region.outputs
    commands = [s.command for s in region.samples]
    arrays = [tuple(cmd.pointers) for cmd in commands]
    assert len({p for a in arrays for p in (*a[:3], *a[7:13])}) == 18
    for cmd, pointers in zip(commands, arrays, strict=True):
        graph = cmd.graph
        live = {t.data_ptr() for t in (graph.x, graph.ids, graph.weights, graph.out, *graph.scratch)}
        assert not live.intersection(pointers)
        assert tuple(pointers[3:7]) == tuple(t.data_ptr() for t in graph.op.packed)
    repeats = 0

    def simulate(i, _):
        cmd = commands[i]
        assert torch.isfinite(cmd.x).all()
        assert torch.isnan(cmd.out).all()
        if not (fault == "skip" and i == 1 and repeats == 2):
            _Moe.compute(arrays[i], cmd.graph.n)
        return cmd.out

    for i, cmd in enumerate(commands):
        cmd.submit = partial(simulate, i)

    def replay():
        nonlocal repeats
        repeats += 1
        assert all(torch.isnan(t).all() for group in fixed for t in group)
        # The two checked live shards no longer participate in the graph.
        # Poisoning them must not affect either expert or the adjacent block.
        for cmd in commands:
            cmd.graph.out.fill_(float("nan"))
            cmd.graph.x.fill_(float("nan"))
            cmd.graph.ids.zero_()
            cmd.graph.weights.zero_()
        region.compute()
        for old, new in zip(fixed, region.outputs, strict=True):
            for dst, src in zip(old, new, strict=True):
                dst.copy_(src)
        region.outputs = fixed
        if repeats == 2 and fault in region.labels:
            fixed[1][region.labels.index(fault)].add_(1)

    try:
        yield replay
    finally:
        assert not any(cmd.graph.op.bank.closed for cmd in commands)


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    stream = NS(npu_stream=70)
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            current_stream=lambda *_: stream, current_device=lambda: None, is_current_stream_capturing=lambda: False
        ),
        raising=False,
    )
    base = _control()
    with ExitStack() as stack:
        stack.callback(base.close)
        bank = pair.int8.DeviceRoutes(torch.device("cpu"), record=_record_guard)
        stack.callback(bank.close)
        live = NS(closed=False, graphs=[None] * 40, hooks=[None] * 40)
        lib = _Moe()
        for i, block in enumerate(base.blocks):
            op = FakeExperts()
            op.stream, op.lib, op.bank = stream, lib, bank
            reader = pair.int8.ExpertReplay(op, True, routes=bank, record=_live)
            stack.callback(reader.close)
            block.mlp = _Int8MLP(i, reader)
            live.graphs[4 + i] = reader
            live.hooks[4 + i] = block.mlp.experts.routed_experts.quant_method.apply
        hooks = pair.checked_hooks(base.blocks, live)
        check = pair.Int8Check(
            base.blocks,
            base.gdn,
            base.context,
            base.metadata,
            base.reduce,
            base.execute,
            base.agree,
            record=partial(_record, stream),
            hooks=hooks,
        )
        check.hc = base.hc
        stack.callback(check.close)
        yield NS(op=check, bank=bank, live=live, lib=lib, stream=stream)
    assert bank.closed and not check.graphs


def test_distinct_routes_and_private_recomputed_mlp_follow_every_step(lab):
    op = lab.op
    op.context().attn_metadata = dict.fromkeys(("0", "1"), NS(num_prefills=1))
    assert op.enter(lambda: 3) == 3 and op.leave(lambda: 4) == 4
    for j, n in enumerate((2, 1, 2, 1)):
        _step(op, n, 1 + j % 2, swap=j > 0)
        region = op.graphs[n][0]
        for block, sample in zip(op.blocks, region.samples, strict=True):
            assert "routed" not in sample.products and len(sample.products) == 7
            assert sample.refs["routed"].data_ptr() != sample.command.out.data_ptr()
            assert torch.equal(sample.command.ids, block.mlp.last[0])
            assert torch.equal(sample.command.weights, block.mlp.last[1])
            assert torch.equal(sample.command.x, sample.refs["mlp.input"])
            assert torch.equal(sample.command.out, sample.refs["routed"])
            assert block.mlp.calls == j + 1
    assert lab.bank.calls == lab.bank.audits == 8
    assert len(lab.lib.calls) == len({p for p, _, _ in lab.lib.calls}) == 8
    assert [stream for _, stream, _ in lab.lib.calls] == [70, 70, 80, 80] * 2
    assert op.stats() == dict(
        calls=4,
        verify_calls=4,
        rows=6,
        second_column=2,
        remaps=1,
        prefills=1,
        graphs=2,
        frozen=56,
        internal_checks=176,
        replays=8,
        state_checks=24,
        route_snapshots=8,
        routed_checks=16,
    )


@pytest.mark.parametrize("fault", ["routed", "repeat", "weight", "id", "input", "peer"])
def test_invalid_or_stale_routes_stop_before_any_private_launch(lab, fault):
    op = lab.op
    if fault == "peer":
        calls = []

        def vote(errors):
            calls.append(errors)
            return {3: ["bad route"]} if len(calls) == 4 else {}

        op.agree = vote
    else:
        op.blocks[1].mlp.fault = fault
    with pytest.raises(RuntimeError, match="staging failed at layer 5"):
        _step(op, 2)
    assert not op.graphs and not op.calls and not lab.lib.calls


@pytest.mark.parametrize("fault", ["skip", "routed", "mlp.input", "merge.local", "hidden", "conv", "ssm1"])
def test_each_routed_shard_and_all_state_checks_survive_the_second_replay(lab, fault):
    lab.op.record = partial(_record, lab.stream, fault=fault)
    with pytest.raises(RuntimeError, match="block=5 " + ("routed" if fault == "skip" else fault)):
        _step(lab.op, 2)
    assert not lab.op.graphs and not lab.op.calls


@pytest.mark.parametrize("fault", ["reader", "join", "verify", "bank", "layer", "width"])
def test_reject_incompatible_live_expert_owner(lab, fault):
    reader = lab.live.graphs[5]
    if fault == "reader":
        lab.live.graphs[5] = lab.live.graphs[4]
    if fault == "join":
        reader.join = object()
    if fault == "verify":
        reader.verify = False
    if fault == "bank":
        reader.routes = None
    if fault == "layer":
        lab.live.hooks[5].layer = object()
    if fault == "width":
        reader.op.width = 128
    with pytest.raises(ValueError, match="pair requires"):
        pair.checked_hooks(lab.op.blocks, lab.live)


@pytest.mark.parametrize("fault", ["scratch", "ids", "weight", "params"])
def test_private_and_shared_metadata_rebinding_rejected(lab, fault):
    _step(lab.op, 2)
    cmd = lab.op.graphs[2][0].samples[0].command
    t = {
        "scratch": cmd.scratch[0],
        "ids": cmd.ids,
        "weight": cmd.graph.op.packed[0],
        "params": cmd.graph.op.params[2][0],
    }[fault]
    t.data = t.clone()
    with pytest.raises(RuntimeError, match="storage changed"):
        _step(lab.op, 2)
    assert lab.op.calls == 1


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_pair_requires_checked_device_routes_and_exact_coverage(tmp_path, monkeypatch, draft, ordered):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    paths = [tmp_path / k for k in ("expert.so", "head.so")]
    for file in paths:
        file.touch()
    flag = "--check-ordered-pair-int8" if ordered else "--check-pair-int8"
    key = "ordered_pair_int8" if ordered else "pair_int8"
    args = options(flag, "--check-fast", "--ri-int8", *map(str, paths), "--ri-device-routes")
    args.interleave_ids, args.mtp = [1, 2, 3], draft
    name = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    config = fast.configuration(args)
    assert config == {name: tuple(map(str, paths)), key: name}
    with pytest.raises(ValueError, match="one INT8 pair"):
        fast.configuration(NS(**dict(vars(args), check_ordered_pair_int8=True, check_pair_int8=True)))
    for k, value in dict(
        ri_device_routes=False,
        check_fast=False,
        ri_qsa=True,
        ri_gdn=True,
        interleave_ids=[1, 2],
        check_segment=True,
        check_pair_cuts=True,
        tp_size=4,
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{k: value})))
    for invalid in ({key: name}, dict(config, ri_qsa=True), dict(config, pair_int8=name, ordered_pair_int8=name)):
        with pytest.raises(ValueError, match="INT8 pair"):
            fast.FastWorker().install_fast_910a(invalid, True)
    with pytest.raises(ValueError, match="INT8 pair"):
        fast.FastWorker().install_fast_910a(config, False)
    history = []
    worker = fast.FastWorker()
    worker.rank, worker.model_runner = 0, object()
    target = object()

    def install(stack, runner, expert, head, verify, device_routes):
        assert device_routes and verify
        stack.callback(history.append, "expert")
        return NS(target=target) if draft else target

    def attach(stack, runner, live_int8, **mode):
        assert mode == ({"ordered": True} if ordered else {"cuts": True}) and live_int8 is target
        stack.callback(history.append, "pair")
        return object()

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    monkeypatch.setitem(sys.modules, "ri_int8_910a", NS(attach=install, attach_mtp=install))
    monkeypatch.setitem(sys.modules, "ri_segment_910a", NS(attach=attach))
    worker.install_fast_910a(dict(reversed(list(config.items()))), True)
    worker.release_fast_910a()
    assert history == ["pair", "expert"]
    stats = dict(
        calls=4,
        verify_calls=4,
        rows=6,
        graphs=2,
        second_column=2,
        remaps=1,
        prefills=1,
        frozen=56,
        replays=8,
        internal_checks=176,
        state_checks=24,
        route_snapshots=8,
        routed_checks=16,
    )
    if ordered:
        drift = {
            k: dict(changed=0, max_abs=0.0, components={})
            for k in ("live_eager", "eager_repeat", "eager_ri", "ri_repeat", "live_ri")
        }
        stats.update(frozen=0, internal_checks=288, eager_experts=16, drift=drift)
    experts = {}
    for p, count in (("", 40), ("draft_", 1)):
        if p and not draft:
            continue
        values = dict(
            calls=count * 5,
            rows=count * 9,
            verify_calls=count * 5,
            graphs=count * 3,
            first_checks=count * 3,
            layers=count,
            head_calls=5,
            head_rows=9,
            head_checked=5,
            head_graphs=2,
            fallbacks=0,
            route_checks=count * 5,
            route_rows=count * 9,
            route_audits=count * 5,
            route_graphs=3,
        )
        experts.update({p + k: v for k, v in values.items()})

    def check(report):
        fast.validate_reports([(i, {name: experts, key: report}) for i in range(8)], 8, config, True)

    check(stats)
    for k in ("frozen", "replays", "route_snapshots", "internal_checks", "state_checks", "routed_checks"):
        with pytest.raises(RuntimeError, match="comparison"):
            check(dict(stats, **{k: stats[k] - 1}))
    if ordered:
        with pytest.raises(RuntimeError, match="comparison"):
            check(dict(stats, eager_experts=15))
        change = dict(changed=1, max_abs=0.001, components={"4.attn.down": 1})
        different = dict(stats, drift=dict(drift, live_eager=change, live_ri=change))
        # Only the two observations against live vLLM can differ by rank.
        replies = [(i, {name: experts, key: different if i == 3 else stats}) for i in range(8)]
        fast.validate_reports(replies, 8, config, True)
        for k in ("live_eager", "eager_repeat", "eager_ri", "ri_repeat", "live_ri"):
            with pytest.raises(RuntimeError, match="coverage"):
                check(dict(stats, drift=dict(drift, **{k: change})))
