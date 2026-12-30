# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for read-only W8A8 draft replay and its TP8 probe."""

import json
import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_live_int8_ri import FakeExperts, _case, _record_guard
from test_probe_ri_joined_tp8 import options as probe_options  # noqa: F401
from test_ri_draft import _Mixer, _Projection
from test_ri_joined_bridge import _Moe
from test_ri_pair_int8 import _live
from tools import fast_worker_910a as fast
from tools import probe_ri_draft_tp8_910a as probe
from tools import probe_ri_joined_tp8_910a as joined
from tools import ri_draft_int8_910a as draft
from tools import ri_int8_910a as int8


@pytest.fixture
def rig(monkeypatch):
    return _rig(monkeypatch)


def _rig(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    stream = NS(npu_stream=70)
    monkeypatch.setattr(
        torch,
        "npu",
        NS(current_stream=lambda d: stream, current_device=lambda: None, is_current_stream_capturing=lambda: False),
        raising=False,
    )
    monkeypatch.setattr(int8, "_record", _record_guard)
    monkeypatch.setattr(int8.ExpertReplay, "_record", staticmethod(_live))
    op = FakeExperts()
    op.stream, op.lib = stream, _Moe()
    return NS(op=op, stream=stream, replays=0, opened=0, released=0, fault=None, votes=[])


@contextmanager
def _record(rig, region):
    region.execution = NS(npu_stream=70)
    region.compute()
    region.capture_stream = NS(npu_stream=80)
    rig.stream.npu_stream = 80
    try:
        region.compute()
    finally:
        rig.stream.npu_stream = 70
    rig.opened += 1
    fixed = region.outputs
    expert = region.expert
    cmd = expert.command
    pointers = tuple(cmd.pointers)
    graph = cmd.graph
    assert len(pointers) == 17 and len(fixed[0]) == 10
    assert pointers[3:7] == tuple(t.data_ptr() for t in rig.op.packed)
    assert not set((*pointers[:3], *pointers[7:13])) & {
        t.data_ptr()
        for t in (graph.x, graph.out, graph.ids, graph.weights, *graph.scratch, expert.ids, expert.weights)
    }
    for name, scratch in zip(("xz", "sx", "act", "az", "sa"), cmd.scratch, strict=True):
        assert (
            len({scratch.data_ptr(), getattr(rig.op, name).data_ptr(), getattr(expert.oracle, name).data_ptr()})
            == 3
        )

    def submit(owner):
        assert owner is region and torch.isnan(cmd.out).all() and torch.isfinite(cmd.x).all()
        _Moe.compute(pointers, graph.n)
        return cmd.out

    cmd.submit = submit

    def replay():
        assert all(torch.isnan(t).all() for t in fixed[0])
        assert torch.isnan(cmd.x).all() and torch.isnan(cmd.out).all()
        # The original reader could be completely overwritten between steps.
        graph.x.zero_()
        graph.out.fill_(float("nan"))
        graph.ids.zero_()
        graph.weights.zero_()
        region.compute()
        for dst, src in zip(fixed[0], region.outputs[0], strict=True):
            dst.copy_(src)
        region.outputs = fixed
        rig.replays += 1
        if rig.fault == "private-route":
            cmd.ids[0, 0] = 256
        if rig.fault == "private-x":
            cmd.x[0, 0] += 1
        if rig.fault in draft._LABELS and rig.replays == 2:
            fixed[0][draft._LABELS.index(rig.fault)].add_(1)

    try:
        yield replay
    finally:
        rig.released += 1


def test_independent_host_projection_oracle_and_full_tp8_suffix(rig, monkeypatch):
    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    monkeypatch.setattr(probe.suffix, "_record", partial(_record, rig))
    reductions = []

    def reduce(x):
        reductions.append(x.shape)
        return x * 8

    stats = probe.verify(hc, 4, rig.op, reduce, lambda t: t.mul_(8), lambda e: rig.votes.append(e) or {})
    assert stats == probe.EXPECTED and not any(rig.votes) and len(rig.votes) == 37
    assert rig.opened == rig.released == 2 and rig.replays == 12
    assert rig.op.calls == 7 and [stream for _, stream, _ in rig.op.lib.calls] == [70, 80, 70, 80]
    # The CPU emulator re-evaluates torch operations on replay. The device
    # runs these last 24 sums from recorded commands, not through Python.
    assert len(reductions) == 8 + 24 + 24
    assert all(n in (1, 2) and d == 2048 for n, d in reductions)


class _Merge:
    _shared_gate_add_enabled = _megamoe_shared_expert_fused = False

    def __init__(self, rig, reader):
        self.rig = rig
        self.ascend_shared_experts = NS(multistream_overlap=False)
        self.moe_config = NS(tp_group=NS(world_size=8), dp_size=1, pcp_size=1)
        self.gate = NS()
        layer = self.routed_experts = NS(quant_method=NS(apply=None))
        layer.quant_method.apply = int8._RoutedCall(layer, reader, NS)

    def _needs_final_output_reduction(self):
        return True

    def _maybe_fused_muls_add(self, shared, routed, *, defer_add_input=None):
        assert defer_add_input is None
        self.local = shared + routed
        if self.rig.fault == "bad-sum":
            self.local.add_(1)
        return self.local


def _plan(gated, residual, injection, reduce, *, expert):
    attn = reduce(gated.repeat(1, 4))
    hidden = residual + attn.repeat(1, 4)
    x = hidden[:, :2048]
    shared = x * 0.125
    routed = expert(x)
    local = shared + routed
    mlp = reduce(local)
    multi = hidden + mlp.repeat(1, 4)
    # Report a repeatable difference against the live sample, never publish it.
    return attn, hidden, x, injection + 1, mlp, multi, multi[:, :2048] + 1, shared, routed, local


@pytest.fixture
def control(rig):
    with ExitStack() as stack:
        bank = int8.DeviceRoutes(rig.op.device)
        stack.callback(bank.close)
        reader = int8.ExpertReplay(rig.op, verify=True, routes=bank)
        stack.callback(reader.close)
        owner = _Merge(rig, reader)
        mlp = NS(experts=owner, replicate_shared_expert=False)
        block = NS(
            self_attn=NS(o_proj=_Projection()), mlp_hyper_connection=_Mixer(False), mlp=mlp, parameters=lambda: ()
        )
        hook = owner.routed_experts.quant_method.apply
        live = NS(closed=False, hooks=[hook], graphs=[reader])
        assert draft.checked_hook(block, live) is hook
        ctx = object()

        def agree(errors):
            rig.votes.append(errors)
            if rig.fault == "peer" and len(rig.votes) == 1:
                return {1: ["peer rejected"]}
            return {}

        check = draft.Int8DraftCheck(
            block, _Mixer(True), _plan, lambda x: x, lambda: ctx, agree, hook=hook, record=partial(_record, rig)
        )
        rig.check, rig.live, rig.owner = check, live, owner
        yield rig, stack
    assert rig.opened == rig.released
    assert "stage" not in vars(bank) and "_maybe_fused_muls_add" not in vars(owner)
    assert "forward" not in vars(block.self_attn.o_proj)
    assert all("combine_and_mix" not in vars(m) for m in (block.mlp_hyper_connection, check.final))
    assert bank.closed and reader.closed


def _step(rig, n, seed=3):
    check, owner = rig.check, rig.owner
    layer = owner.routed_experts
    gated = torch.full((n, 512), 0.25 * seed, dtype=torch.float16)
    residual = torch.zeros(n, 8192).half()
    inj = torch.randn(n, 272).half()[:, 256:260]
    before = tuple(t.clone() for t in (gated, residual, inj))
    projection = check.block.self_attn.o_proj
    p = projection.forward(gated)
    assert p is projection.result
    mix = check.block.mlp_hyper_connection
    m = mix.combine_and_mix(residual, p[0], inj)
    assert m is mix.result
    _, weights, ids = _case(n, seed)
    x = m[1]
    routed = layer.quant_method.apply(layer, x, weights.float(), ids).routed_out
    graph = check.reader.graphs[n]
    if rig.fault == "live-id":
        graph.ids[0, 0] = (ids[0, 0] + 1) % 256
    if rig.fault == "live-weight":
        graph.weights.zero_()
    if rig.fault == "live-input":
        graph.x.zero_()
    if rig.fault == "live-routed":
        routed.add_(1)
    if rig.fault == "audit":
        check.routes.audits -= 1
    if rig.fault == "repeat":
        layer.quant_method.apply(layer, x, weights, ids)
    shared = x * 0.125
    if rig.fault == "skip":
        local = shared + routed
    else:
        local = owner._maybe_fused_muls_add(shared, routed, defer_add_input=None)
        assert local is owner.local
    if rig.fault == "duplicate":
        owner._maybe_fused_muls_add(shared, routed)
    result = check.final.combine_and_mix(m[0], local, m[2])
    assert result is check.final.result and check.merge is check.checked is None
    assert all(torch.equal(a, b) for a, b in zip(before, (gated, residual, inj), strict=True))
    if n <= 2:
        region = check.graphs[n][0]
        assert torch.equal(region.expert.command.ids, ids)
        assert torch.equal(region.expert.command.weights, weights)
        assert torch.equal(region.outputs[0][6], result[1] + 1)
        assert result[1].data_ptr() != region.outputs[0][6].data_ptr()


def test_mixed_shape_restore_checked_routes_and_preserve_proposals(control):
    lab, stack = control
    op = lab.check
    op.install(stack)
    for seed, n in enumerate((5, 2, 1, 2, 1, 2), 1):
        _step(lab, n, seed)
    stats = op.stats()
    assert stats["route_snapshots"] == stats["calls"] == 5
    assert stats["graphs"] == 2 and stats["rows"] == 8 and stats["prefill_rows"] == 5
    assert stats["replays"] == stats["eager_experts"] == lab.replays == 10
    assert stats["drift"]["live_ri"] == dict(changed=5, components={"40.sample": 5}, max_abs=1.0)
    assert stats["drift"]["live_ri"] == stats["drift"]["live_eager"]
    assert lab.op.calls == op.reader.calls == op.routes.audits == 6
    assert len(lab.op.lib.calls) == 4 and len(lab.votes) == 25
    stack.close()
    assert op.closed and not op.graphs


@pytest.mark.parametrize(
    "fault",
    [
        "live-id",
        "live-weight",
        "live-input",
        "live-routed",
        "audit",
        "repeat",
        "peer",
        "bad-sum",
        "skip",
        "duplicate",
    ],
)
def test_invalid_draft_step_never_launches_private_expert(control, fault):
    rig, stack = control
    rig.fault = fault
    rig.check.install(stack)
    with pytest.raises(RuntimeError, match="INT8 draft|draft route|merge order"):
        _step(rig, 2)
    assert not rig.opened and not rig.op.lib.calls and not rig.check.calls


@pytest.mark.parametrize("fault", [*draft._LABELS, "private-x", "private-route"])
def test_no_credit_for_unsafe_second_replay_or_any_output_drift(control, fault):
    rig, stack = control
    rig.fault = fault
    rig.check.install(stack)
    with pytest.raises(RuntimeError, match="not repeatable|INT8 draft check failed"):
        _step(rig, 1)
    assert rig.replays == (1 if fault == "private-route" else 2)
    assert not rig.check.calls and not rig.check.graphs


@pytest.mark.parametrize(
    "fault", ["target", "closed", "join", "routes", "verify", "replicate", "stream", "width", "reader", "dp"]
)
def test_require_draft_specific_ownership(control, fault):
    rig, _ = control
    live, block, reader = rig.live, rig.check.block, rig.check.reader
    if fault == "target":
        live.hooks *= 40
    elif fault == "closed":
        live.closed = True
    elif fault == "join":
        reader.join = object()
    elif fault == "routes":
        reader.routes = None
    elif fault == "verify":
        reader.verify = False
    elif fault == "replicate":
        block.mlp.replicate_shared_expert = True
    elif fault == "stream":
        rig.owner.ascend_shared_experts.multistream_overlap = True
    elif fault == "width":
        reader.op.width = 128
    elif fault == "reader":
        live.graphs[0] = object()
    else:
        rig.owner.moe_config.dp_size = 2
    with pytest.raises(ValueError, match="draft reader"):
        draft.checked_hook(block, live)


@pytest.mark.parametrize("fault", [None, "sp", "tail", "ep", "overlap", "existing", "rank"])
def test_attach_to_single_full_row_predictor_only(control, monkeypatch, fault):
    lab, stack = control
    block, final = lab.check.block, lab.check.final
    block.layer_type, block.ple = "indexed_attention", None
    block.use_sequence_parallel, block.use_hc_sequence_parallel = fault == "sp", False
    proj = block.self_attn.o_proj
    proj.tp_size, proj.tp_rank = 8, 1 if fault == "rank" else 0
    proj.input_is_parallel = proj.reduce_results = proj.return_bias = True
    proj.weight = torch.empty(2048, 512, dtype=torch.float16, device="meta")
    block.mlp.shared_expert = NS(down_proj=NS(reduce_results=False))
    owner = lab.owner
    owner.is_internal_router = True
    owner.moe_config.is_sequence_parallel = owner.moe_config.skip_final_all_reduce = False
    owner.routed_scaling_factor = 1
    owner.routed_input_transform = owner.routed_output_transform = None
    owner.ascend_shared_experts.multistream_overlap = fault == "overlap"
    owner.ascend_shared_experts.parallel_mode = lambda: NS(name="TENSOR_PARALLEL")
    routed = owner.routed_experts
    routed.router, routed.use_ep, routed.apply_router_weight_on_input = NS(eplb_state=None), fault == "ep", False
    routed.w13_weight = torch.empty(256, 128, 2048, device="meta", dtype=torch.half)
    routed.w2_weight = torch.empty(256, 2048, 64, device="meta", dtype=torch.half)
    predictor = NS(
        num_mtp_layers=1,
        layers=[block],
        use_hc_sequence_parallel=False,
        hyper_connection_mixer=final,
        _prefill_rows=object() if fault == "tail" else None,
    )
    runner = NS(speculator=NS(model=NS(model=predictor), num_speculative_steps=1))
    tp = NS(world_size=8, rank_in_group=0, device_communicator=NS())
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", NS(get_pp_group=lambda: NS(world_size=1), get_tp_group=lambda: tp)
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ascend_config", NS(get_ascend_config=lambda: NS(enable_force_eplb=False))
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp", NS(hc_910a=NS(_hook=None)))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe", NS(moe_910a=NS(_fused_executor=None)))
    monkeypatch.setattr(draft, "make_plan", lambda *args: _plan)
    monkeypatch.setattr(
        probe.suffix.segment, "_domain", lambda *_: (lab.check.reduce, lab.check.context, lab.check.agree)
    )
    if fault == "existing":
        owner._maybe_fused_muls_add = old = object()
    if fault:
        with pytest.raises(ValueError):
            probe.suffix.attach(stack, runner, live_int8=lab.live)
        assert "forward" not in vars(proj) and "stage" not in vars(lab.check.routes)
        if fault == "existing":
            assert owner._maybe_fused_muls_add is old
            del owner._maybe_fused_muls_add
        return
    op = probe.suffix.attach(stack, runner, live_int8=lab.live)
    assert isinstance(op, draft.Int8DraftCheck) and op.hook is lab.live.hooks[0]
    op.record = partial(_record, lab)
    lab.check = op
    _step(lab, 3)
    _step(lab, 2)
    assert op.stats()["route_snapshots"] == 1


def _options(tmp_path):
    paths = [tmp_path / f for f in ("experts.so", "head.so")]
    for p in paths:
        p.touch()
    args = options("--check-draft-int8", "--ri-int8", *map(str, paths), "--ri-device-routes", "--check-fast")
    args.mtp, args.interleave_ids = True, [1, 2, 3]
    return args


def test_worker_dependency_order_and_exclusivity(monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    args = _options(tmp_path)
    cfg = fast.configuration(args)
    assert cfg["draft_int8"] == "ri_int8_mtp_routes"
    for key, value in dict(
        mtp=False,
        tp_size=4,
        ri_device_routes=False,
        check_fast=False,
        ri_int8=None,
        ri_gdn=True,
        check_draft_suffix=True,
        check_pair_int8=True,
        check_ordered_pair_int8=True,
        ri_qsa=True,
        max_num_batched_tokens=17,
        prompt_ids=[1],
        interleave_ids=[1, 2],
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{key: value})))
    worker = fast.FastWorker()
    worker.rank, worker.model_runner = 4, object()
    for invalid in ({"draft_int8": True}, dict(cfg, ri_qsa=True), dict(cfg, draft_int8="ri_int8_routes")):
        with pytest.raises(ValueError, match="INT8 draft"):
            worker.install_fast_910a(invalid, True)
    with pytest.raises(ValueError, match="INT8 draft"):
        worker.install_fast_910a(cfg, False)
    history, proposal = [], object()

    def install(stack, runner, *args, device_routes):
        assert device_routes and args[-1] is True
        stack.callback(history.append, "reader")
        return NS(target=object(), draft=proposal)

    def attach(stack, runner, *, live_int8):
        assert live_int8 is proposal
        stack.callback(history.append, "suffix")
        return object()

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    monkeypatch.setitem(sys.modules, "ri_int8_910a", NS(attach_mtp=install))
    monkeypatch.setitem(sys.modules, "ri_draft_910a", NS(attach=attach))
    assert worker.install_fast_910a(dict(reversed(list(cfg.items()))), True) == 4
    worker.release_fast_910a()
    assert history == ["suffix", "reader"]


def _reports(requests):
    stats = deepcopy(probe.EXPECTED)
    stats.pop("injection_checks")
    for key in (
        "calls",
        "verify_calls",
        "rows",
        "prefills",
        "prefill_rows",
        "route_snapshots",
        "eager_experts",
        "replays",
    ):
        stats[key] *= requests
    expert = {}
    for prefix, layers, steps, rows in (("", 40, 6, 11), ("draft_", 1, 7, 12)):
        calls, total = steps * layers * requests, rows * layers * requests
        values = dict(
            calls=calls,
            verify_calls=calls,
            rows=total,
            layers=layers,
            graphs=3 * layers,
            first_checks=3 * layers,
            fallbacks=0,
            head_calls=steps * requests,
            head_checked=steps * requests,
            head_rows=steps * requests,
            head_graphs=1,
            route_graphs=3,
            route_checks=calls,
            route_audits=calls,
            route_rows=total,
        )
        expert.update({prefix + k: v for k, v in values.items()})
    return [(i, dict(draft_int8=deepcopy(stats), ri_int8_mtp_routes=deepcopy(expert))) for i in range(8)]


def test_rank_and_request_counts_and_live_drift(monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    cfg = fast.configuration(_options(tmp_path))
    validate = partial(fast.validate_reports, tp=8, options=cfg, verify=True, prompt_rows=3)
    first = validate(_reports(1))
    reports = _reports(2)
    change = dict(changed=1, components={"40.routed": 1}, max_abs=0.1)
    reports[4][1]["draft_int8"]["drift"].update(live_ri=change, live_eager=change)
    validate(reports, previous=first)
    # The reader and suffix can agree with each other but classify a row
    # of the actual prompt as decode. Check the caller's prompt too.
    with pytest.raises(RuntimeError, match="draft suffix coverage"):
        validate(reports, previous=first, prompt_rows=4)
    for field in ("prefills", "prefill_rows", "rows", "route_snapshots", "replays", "eager_experts"):
        bad = deepcopy(reports)
        for _, data in bad:
            data["draft_int8"][field] -= 1
        with pytest.raises(RuntimeError, match="draft suffix coverage"):
            validate(bad, previous=first)
    for key in ("live_eager", "eager_ri", "ri_repeat", "eager_repeat"):
        bad = deepcopy(reports)
        bad[7][1]["draft_int8"]["drift"][key] = change
        with pytest.raises(RuntimeError, match="rank 7"):
            validate(bad, previous=first)


@pytest.mark.parametrize("rows", [6, 12])
def test_one_graph_then_second_shape_with_interleaved_prompts(monkeypatch, tmp_path, rows):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    validate = partial(fast.validate_reports, tp=8, options=fast.configuration(_options(tmp_path)), verify=True)
    a, ab = _reports(1), _reports(2)
    for _, data in a:
        data["draft_int8"].update(rows=rows, graphs=1, prefill_rows=5)
        data["ri_int8_mtp_routes"].update(
            draft_rows=rows + 5,
            draft_route_rows=rows + 5,
            draft_graphs=2,
            draft_first_checks=2,
            draft_route_graphs=2,
        )
    prior = validate(a, prompt_rows=5)
    for _, data in ab:
        data["draft_int8"].update(prefill_rows=8)
        data["ri_int8_mtp_routes"].update(
            draft_rows=26, draft_route_rows=26, draft_graphs=4, draft_first_checks=4, draft_route_graphs=4
        )
    validate(ab, previous=prior, prompt_rows=3)


@pytest.mark.parametrize("fault", [None, "model", "pair", "timer", "missing", "drift", "count"])
def test_probe_mode_and_all_rank_publication(monkeypatch, probe_options, capsys, fault):  # noqa: F811
    def spawn(fn, args, nprocs, join):
        assert fault not in ("model", "pair", "timer")
        directory, cfg = args
        assert nprocs == 8 and join and cfg.check_draft_int8 and cfg.checkpoint is None
        for i in range(8):
            data = dict(rank=i, layer=None, graphs=2, checks=10, rows=15, max_abs=0, draft=deepcopy(probe.EXPECTED))
            if i == 5:
                if fault == "missing":
                    data.pop("draft")
                if fault == "drift":
                    data["draft"]["drift"]["live_ri"]["changed"] = 1
                if fault == "count":
                    data["draft"]["eager_experts"] -= 1
            (directory / f"rank-{i}.json").write_text(json.dumps(data))

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    source = ["--model", "."] if fault == "model" else ["--synthetic"]
    args = (
        probe_options
        + ["--check-draft-int8", *source]
        + {"pair": ["--check-pair"], "timer": ["--time-joined"]}.get(fault, [])
    )
    if fault:
        with pytest.raises(SystemExit if fault in ("model", "pair", "timer") else RuntimeError):
            joined.main(args)
        assert "RI_JOINED_TP8_OK" not in capsys.readouterr().out
    else:
        joined.main(args)
        tag, report = capsys.readouterr().out.split(" ", 1)
        assert tag == "RI_JOINED_TP8_OK" and json.loads(report)["synthetic_draft_int8_per_rank"] == probe.EXPECTED
