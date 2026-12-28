# SPDX-License-Identifier: Apache-2.0
"""CPU model of the delayed HC handoff. No HCCL or CANN dependency."""

from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from tools import fast_worker_910a as fast
from tools import ri_bridge_910a as ri


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")


class Source:
    def combine_and_mix(self, hidden, output, injection):
        self.last = hidden, output, injection
        return self.last


class Runner:
    _fused_output_is_reduced = _shared_gate_add_returns_reduced_output = False

    def __init__(self, name):
        self.layer_name = name
        self.eager = 0

    def _needs_final_output_reduction(self):
        return True

    def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced):
        self.eager += 1
        states.mul_(4)
        return states[..., :trunc_size] if trunc_size else states


def _mixer(final=False):
    return NS(
        hc_norm=NS(weight=torch.arange(8192).half() / 32768),
        config=NS(rms_norm_eps=1e-6),
        hc_count=4,
        use_combine=not final,
        hc_two_stage_max_tokens=0,
    )


def _model(draft=False):
    layers = []
    for i in range(1 if draft else 40):
        mlp = NS(experts=Runner(str(i)), is_sequence_parallel=False, replicate_shared_expert=False)
        layers.append(
            NS(
                mlp=mlp,
                mlp_hyper_connection=Source(),
                attn_hyper_connection=_mixer(),
                ple=object() if i == 1 else None,
                use_hc_sequence_parallel=False,
                use_sequence_parallel=False,
            )
        )
    return NS(layers=layers, hyper_connection_mixer=_mixer(True))


@contextmanager
def _record(region, corrupt=None):
    region.compute()

    def replay():
        region.compute()
        if corrupt is not None:
            region.outputs[corrupt].add_(1)

    yield replay


def _bridge(verify=True, corrupt=None, count=1, draft=False):
    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    links = [ri.Link(Source(), Runner(str(i)), _mixer(i == count - 1)) for i in range(count)]
    if draft:
        links.append(ri.Link(Source(), Runner("draft"), _mixer(True), True))
    ctx = NS(no_compile_layers={link.runner.layer_name: link.runner for link in links})
    return ri.Bridge(
        hc,
        links,
        verify,
        lambda x: x * 4,
        lambda: ctx,
        lambda errors: errors,
        record=partial(_record, corrupt=corrupt),
    )


def _inputs(n, seed=1):
    gen = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n, 8192, generator=gen).half()
    shard = torch.randn(n, 2048, generator=gen).half()
    injection = torch.randn(n, 272, generator=gen).half()[:, 256:260]
    return hidden, shard, injection


def _step(op, i, n, seed=1, trunc=None):
    link = op.links[i]
    hidden, states, inj = _inputs(n, seed)
    original = states.clone()
    receiver = link.receiver
    ref = op.hc._hc_combine_norm(hidden, original * 4, inj, receiver.hc_norm.weight, 1e-6, 4)
    result = link.source.combine_and_mix(hidden, states.clone(), inj)
    assert result is link.source.last
    reduced = link.runner._maybe_reduce_final_output(states, trunc, False)
    assert reduced.data_ptr() == states.data_ptr() and torch.equal(states, original * 4)
    if n <= 2:
        with pytest.raises(RuntimeError, match="Unconsumed"):
            op.stats()
    # The enclosing MLP returns a view, not necessarily the same object.
    out = op.hc.hc_combine_norm(hidden, reduced.view(n, -1), inj, receiver.hc_norm.weight, 1e-6, 4)
    assert all(ri._bitwise_equal(a, b) for a, b in zip(out, ref, strict=True))
    return out


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("trunc", [None, 0, 2048])
def test_first_use_reuse_and_live_views(verify, trunc):
    op = _bridge(verify)
    source, runner, _, _ = op.links[0]
    with ExitStack() as stack:
        op.install(stack)
        _step(op, 0, 5, trunc=trunc)
        assert not op.graphs and runner.eager == 1
        a = _step(op, 0, 2, trunc=trunc)
        saved = [t.clone() for t in a]
        _step(op, 0, 1, 2, trunc)
        _step(op, 0, 2, 3, trunc)
        assert all(torch.equal(x, y) for x, y in zip(a, saved, strict=True))
        assert runner.eager == (4 if verify else 3)
        assert op.stats() == dict(
            calls=3,
            rows=5,
            graphs=2,
            verify_calls=runner.eager - 1,
            prefills=1,
            sites=1,
            draft_calls=0,
            draft_rows=0,
        )
        assert torch.equal(op.hc.hc_gate_mix(a[0], a[1], 4), op.hc._hc_gate_mix(*a, 4))
    assert op.closed and not op.graphs and op.hc._hook is None
    assert "combine_and_mix" not in vars(source) and "_maybe_reduce_final_output" not in vars(runner)


@pytest.mark.parametrize("fault", [0, 1, 2, "peer", "nan"])
def test_failure_on_any_rank_before_in_place_write(fault):
    op = _bridge(verify=False, corrupt=fault if isinstance(fault, int) else None)
    source, runner, _, _ = op.links[0]
    errors = []
    op.agree = lambda err: errors.append(err) or ({3: ["peer"]} if fault == "peer" else {})
    with ExitStack() as stack:
        op.install(stack)
        hidden, states, inj = _inputs(2)
        if fault == "nan":
            hidden[0, 10] = float("nan")
        before = states.clone()
        source.combine_and_mix(hidden, states.clone(), inj)
        with pytest.raises(RuntimeError, match="differs from the original"):
            runner._maybe_reduce_final_output(states, None, False)
        assert len(errors) == 1 and bool(errors[0]) == (fault != "peer")
        assert torch.equal(states, before) and not op.graphs and op.checked == 0


@pytest.mark.parametrize("fault", ["hidden", "sum", "injection", "weight", "eps", "ctx", "gate"])
def test_only_matching_consumer_can_read_handoff(fault):
    op = _bridge()
    source, runner, receiver, _ = op.links[0]
    with ExitStack() as stack:
        op.install(stack)
        hidden, shard, inj = _inputs(1)
        source.combine_and_mix(hidden, shard.clone(), inj)
        reduced = runner._maybe_reduce_final_output(shard, None, False)
        args = [hidden, reduced, inj, receiver.hc_norm.weight, 1e-6, 4]
        if fault == "ctx":
            op.context = object
        elif fault == "eps":
            args[4] = 1e-5
        elif fault != "gate":
            k = ["hidden", "sum", "injection", "weight"].index(fault)
            args[k] = args[k].clone()
        with pytest.raises(RuntimeError, match="Unexpected"):
            if fault == "gate":
                op.hc.hc_gate_mix(hidden, hidden, 4)
            else:
                op.hc.hc_combine_norm(*args)
        assert not op.counts


@pytest.mark.parametrize(
    "fault",
    [
        "queue",
        "owner",
        "shared",
        "reduced",
        "flag",
        "trunc",
        "dtype",
        "strides",
        "ctx",
        "source",
        "storage",
        "weight",
    ],
)
def test_guards_reject_before_unsafe_replay(fault, monkeypatch):
    op = _bridge(verify=False, count=2)
    source, runner, receiver, _ = op.links[0]
    with ExitStack() as stack:
        op.install(stack)
        _step(op, 0, 2)
        hidden, shard, inj = _inputs(2)
        source.combine_and_mix(hidden, shard.clone(), inj)
        if fault == "queue":
            monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
        elif fault == "owner":
            op.context().no_compile_layers[runner.layer_name] = object()
        elif fault == "shared":
            runner._shared_gate_add_returns_reduced_output = True
        elif fault == "reduced":
            runner._fused_output_is_reduced = True
        elif fault == "dtype":
            shard = shard.float()
        elif fault == "strides":
            shard = shard.t().contiguous().t()
        elif fault == "ctx":
            op.context = object
        elif fault == "source":
            runner = op.links[1].runner
        elif fault == "storage":
            receiver.hc_norm.weight.data = receiver.hc_norm.weight.clone()
        elif fault == "weight":
            receiver.hc_norm.weight = receiver.hc_norm.weight.view(-1)
        before = shard.clone()
        with pytest.raises(RuntimeError, match="shard|changed"):
            runner._maybe_reduce_final_output(shard, 2000 if fault == "trunc" else None, fault == "flag")
        assert torch.equal(before, shard)


def test_links_skip_ple_input_and_include_both_final_mixers():
    model, draft = _model(), _model(True)
    links = list(ri._links(model))
    assert len(links) == 39
    for i, link in enumerate(links, 1):
        assert link.source is model.layers[i].mlp_hyper_connection
        assert link.runner is model.layers[i].mlp.experts
        assert link.receiver is (
            model.layers[i + 1].attn_hyper_connection if i < 39 else model.hyper_connection_mixer
        )
    (last,) = ri._links(draft, draft=True)
    assert last.draft and last.receiver is draft.hyper_connection_mixer
    model.layers[3].mlp.replicate_shared_expert = True
    with pytest.raises(ValueError, match="Unsupported"):
        list(ri._links(model))
    model.layers[3].ple = object()
    with pytest.raises(ValueError, match="full Qwen4"):
        list(ri._links(model))


@pytest.mark.parametrize("draft,verify", [(False, True), (True, False), (True, True)])
def test_reports_distinguish_target_draft_and_missing_steps(draft, verify):
    op = _bridge(verify, count=39, draft=draft)
    tp = 8 if draft else 4
    config = {"ri_bridge": "mtp" if draft else "ar"}
    with ExitStack() as stack:
        op.install(stack)
        previous = None
        for request in (1, 2):
            for i, link in enumerate(op.links):
                _step(op, i, 5)
                _step(op, i, 2 if draft else 1)
                if not link.draft:
                    _step(op, i, 1)
            stats = op.stats()
            reports = [(i, {"ri_bridge": stats}) for i in range(tp)]
            current = fast.validate_reports(reports, tp, config, verify, previous)
            assert stats["calls"] == (78 + draft) * request and stats["draft_calls"] == request * draft
            assert stats["graphs"] == (79 if draft else 39)
            for key in ("rows", "graphs", "draft_calls", "draft_rows", "sites", "prefills", "verify_calls"):
                invalid = dict(stats, **{key: stats[key] + 1})
                with pytest.raises(RuntimeError, match="coverage|Unchecked"):
                    fast.validate_reports(
                        [(i, {"ri_bridge": invalid}) for i in range(tp)], tp, config, verify, previous
                    )
            previous = current


def test_conflicts_early_close_and_existing_hook():
    op = _bridge()
    op.hc._set_hook(object())
    with pytest.raises(ValueError, match="unmodified"), ExitStack() as stack:
        op.install(stack)
    op.hc._set_hook(None)
    with ExitStack() as stack:
        op.install(stack)
        source, runner, _, _ = op.links[0]
        with pytest.raises(RuntimeError, match="Missing"):
            runner._maybe_reduce_final_output(torch.ones(2, 2048).half(), None, False)
        source.combine_and_mix(*_inputs(2))
        with pytest.raises(RuntimeError, match="reentrant"):
            source.combine_and_mix(*_inputs(2))
        with pytest.raises(RuntimeError, match="Unconsumed"):
            op.stats()
    op.close()
    assert not op.ready and not op.pending and op.hc._hook is None


def test_cli_conflicts_and_unchunked_prompts(tmp_path):
    lib = tmp_path / "hc.so"
    lib.touch()
    args = options("--ri-bridge", "--check-fast")
    with pytest.raises(ValueError, match="3..16"):
        fast.configuration(args)
    args.interleave_ids = None
    assert fast.configuration(args) == {"ri_bridge": "ar"}
    args.mtp = True
    assert fast.configuration(args) == {"ri_bridge": "mtp"}
    for opt in ("fused_hc", "stream_hc"):
        with pytest.raises(ValueError, match="HC hook"):
            fast.configuration(NS(**dict(vars(args), **{opt: str(lib)})))
    with pytest.raises(ValueError, match="conflicting"):
        fast.FastWorker().install_fast_910a({"ri_bridge": "ar", "hc": str(lib)}, False)
