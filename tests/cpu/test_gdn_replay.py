"""Exercise 910A eager cache updates with a CPU stand-in for model-RI."""

import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

from tools import probe, probe_gdn_graph_910a as graph, qwen4_gdn_replay as replay
from tools.qwen4_steps import StepWorker


@pytest.fixture(scope="module")
def gdn():
    return load_overlay("attention/gdn_910a.py")


@pytest.fixture
def stream(monkeypatch):
    events = []

    @contextmanager
    def model(_acl, record, execution):
        events.append("build")
        record(1)
        try:

            def run():
                events.append("replay")
                record(1)

            yield run
        finally:
            events.append("close")

    monkeypatch.setattr(graph, "model_ri", model)
    monkeypatch.setattr(graph, "_Acl", object)
    monkeypatch.setattr(graph, "_external_stream", lambda _: nullcontext())
    return NS(events=events, synchronize=lambda: None)


class Layer:
    num_k_heads, num_v_heads, tp_size = 1, 2, 1
    head_k_dim = head_v_dim = conv_kernel_size = 4
    activation = "silu"

    def __init__(self, gdn, spec, transposed=False, dtype=torch.float32):
        self.gdn, self.num_spec = gdn, int(spec)
        self.generator = torch.Generator().manual_seed(84)
        self.conv1d = NS(weight=self.rand(16, 1, 4), bias=None)
        self.A_log, self.dt_bias = self.rand(2), self.rand(2)
        self.norm = NS(weight=self.rand(4), group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6)
        conv = torch.full((9, 3 + self.num_spec, 16), float("nan"))
        if transposed:
            conv = conv.transpose(1, 2).contiguous()
        self.kv_cache = conv, torch.full((9, 2, 4, 4), float("nan"), dtype=dtype)

    def rand(self, *shape):
        return torch.randn(shape, generator=self.generator) * 0.3

    def _forward_core(self, x, b, a, out, z):
        self.gdn.forward_core_910a(self, x, b, a, out, z=z, metadata=self.md)
        return out

    def call(self, n, slots, *, initial=False, resume=None, decode=False):
        spec = resume is not None
        self.md = NS(
            num_actual_tokens=n,
            num_decodes=int(decode),
            num_prefills=int(not spec and not decode),
            num_spec_decodes=int(spec),
            num_spec_decode_tokens=n if spec else 0,
            checkpoint=None,
            spec_sequence_masks=None,
            spec_query_start_loc=torch.tensor([0, n]) if spec else None,
            spec_state_indices_tensor=torch.tensor([slots]) if spec else None,
            num_accepted_tokens=torch.tensor([resume]) if spec else None,
            non_spec_query_start_loc=torch.tensor([0, n]),
            non_spec_state_indices_tensor=torch.tensor(slots[:1]),
            has_initial_state=torch.tensor([initial]),
        )
        x, b, a, z = self.rand(n, 16), self.rand(n, 2), self.rand(n, 2), self.rand(n, 2, 4)
        out = torch.empty_like(z)
        assert self._forward_core(x, b, a, out, z=z) is out
        for tensor in (x, b, a, z, out):
            tensor.fill_(float("nan"))  # worker storage can be reused immediately


def capture(layer, slots=(2, 5)):
    with ExitStack() as stack:
        records = replay.attach(stack, layer, layer.gdn, lambda: layer.md)
        layer.call(3, slots)
        if layer.num_spec:
            layer.call(2, slots, resume=1)
            layer.call(2, slots, resume=2)  # previous draft accepted
            layer.call(2, slots, resume=1)  # previous draft rejected
            layer.call(1, slots, resume=2)  # short final row, no second write
            steps = [(3, 1, 0), (2, 1, 1), (2, 2, 1), (2, 1, 1), (1, 2, 0)]
        else:
            layer.call(2, slots, initial=True)
            layer.call(1, slots, decode=True)
            steps = [(3, 1, 0), (2, 1, 0), (1, 1, 0)]
        layer.call(1, slots, decode=True)  # outside the visible scheduler stop
        records[-1].core.fill_(float("nan"))
    assert "_forward_core" not in vars(layer)
    return records, {"steps": steps, "extra": 1}


@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_ar_and_k1_reuse_rollback_and_empty_barriers(gdn, stream, spec, transposed, dtype):
    layer = Layer(gdn, spec, transposed, dtype)
    records, plans = zip(*(capture(layer, slots) for slots in [(2, 5), (7, 3), (2, 5)]), strict=True)
    before = [tensor.clone() for tensor in layer.kv_cache]
    stats = replay.replay_requests(gdn, layer, records, plans, stream)
    assert all(graph._bitwise_equal(t, ref) for t, ref in zip(layer.kv_cache, before, strict=True))
    assert stats["rows"] == 3 * (10 if spec else 6)
    assert stats["state_writes"] == 3 * (8 if spec else 3)
    assert stats["empty"] == 3
    assert stats["reloads"] == 3 * ((5 if spec else 3) if dtype == torch.float16 else (2 if spec else 1))
    assert stream.events == ["build"] + ["replay"] * (stats["rows"] + 3) + ["close"]
    assert probe.check_gdn_replays(list(enumerate([stats] * 8)), plans, 8) == stats


@pytest.mark.parametrize(
    "field,reason",
    [
        ("initial", "request boundary"),
        ("conv_in", "resumed convolution"),
        ("state_in", "resumed SSM"),
        ("core", "gated core"),
        ("states", "stored SSM"),
        ("conv_out", "convolution write"),
        ("resume", "sampler resume"),
        ("count", "worker step count"),
        ("fresh", "fresh SSM"),
    ],
)
def test_detect_stale_or_missing_state(gdn, stream, field, reason):
    layer = Layer(gdn, True)
    records, plan = capture(layer)
    if field == "initial":
        records[0].initial = True
    elif field == "states":
        records[2].states[1].add_(1)  # rejected column still has to match its write
    elif field == "resume":
        plan["steps"][2] = (2, 1, 1)
    elif field == "count":
        records.pop()
    elif field == "fresh":
        records[0].state_in.add_(1)
    else:
        getattr(records[4], field).add_(1)
    with pytest.raises((ValueError, AssertionError), match=reason):
        replay.replay_requests(gdn, layer, [records], [plan], stream)
    assert not stream.events or stream.events[-1] == "close"


@pytest.mark.parametrize("slots,resume", [((0, 2), 1), ((3, 3), 1), ((2, 9), 2), ((2, 4), 0), ((2, 4), 3)])
def test_refuse_bad_indices_before_real_call(gdn, slots, resume):
    layer = Layer(gdn, True)
    with ExitStack() as stack:
        replay.attach(stack, layer, gdn, lambda: layer.md)
        with pytest.raises(ValueError, match="slots|resume"):
            layer.call(2, slots, resume=resume)
        with pytest.raises(ValueError, match="request boundary"):
            layer.call(2, (1, 2), initial=True)
        with pytest.raises(ValueError, match="overwrite"):
            replay.attach(stack, layer, gdn, lambda: layer.md)
    assert all(torch.isnan(t).all() for t in layer.kv_cache)
    assert "_forward_core" not in vars(layer)


def test_report_and_rank_accounting():
    plan = replay.schedule(
        {"steps": [{"ids": [4, 5], "before": {"resume": 1}, "drafts": 0}], "extra_worker_steps": 0}
    )
    good = dict(layout=[[[2, [3], 0, 1]]], rows=2, state_writes=1, empty=1, reloads=1)
    for replies in ([(0, good)], [(0, good), (0, good)], [(0, good), (1, {**good, "rows": 3})]):
        with pytest.raises(RuntimeError):
            probe.check_gdn_replays(replies, [plan], 2)
    for bad in (
        dict(layout=[]),
        dict(empty=0),
        dict(state_writes=2),
        dict(rows=3),
        dict(reloads=0),
        dict(layout=[[[2, [0], 0, 1]]]),
        dict(layout=[[[2, [2, 2], 0, 2]]]),
    ):
        with pytest.raises(RuntimeError):
            probe.check_gdn_replays([(0, {**good, **bad})], [plan], 1)


def test_non_driver_removes_hooks_and_discards_samples_on_abort(gdn, monkeypatch):
    layer = Layer(gdn, False)
    monkeypatch.setattr(replay, "attach_target", lambda stack, obj: replay.attach(stack, obj, gdn, lambda: obj.md))
    worker = StepWorker()
    worker.rank = 3
    worker.model_runner = NS(
        sample=None, postprocess_sampled=None, get_model=lambda: NS(model=NS(layers=[NS(linear_attn=layer)]))
    )
    worker.start_qwen4_steps(verify_gdn=True)
    layer.call(3, (1,))
    with pytest.raises(RuntimeError, match="during generation"):
        worker.verify_gdn_replays([])
    assert worker.finish_qwen4_steps("unused") is None
    assert len(worker._gdn_requests) == 1 and "_forward_core" not in vars(layer)
    worker.start_qwen4_steps(verify_gdn=True)
    worker.destroy_worker_extension()
    assert not worker._gdn_requests and "_forward_core" not in vars(layer)


@pytest.mark.parametrize(
    "extra",
    [
        ["--tp-size", "4"],
        ["--repeat", "1"],
        ["--max-tokens", "17"],
        ["--int8-moe", "unused"],
        ["--pd-role", "consumer"],
        ["--init-only"],
    ],
)
def test_unsupported_combinations_fail_before_import(monkeypatch, tmp_path, extra, capsys):
    (tmp_path / "config.json").write_text('{"architectures": ["Qwen4ExpForCausalLM"]}')
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--verify-ri-gdn",
            "--trace-steps",
            str(tmp_path / "trace"),
            "--kv-cache-mib",
            "256",
            "--repeat",
            "2",
            "--interleave-ids",
            "4",
            "5",
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        probe.main()
    expected = "--interleave-ids requires" if extra[0] in ("--repeat", "--init-only") else "--verify-ri-gdn needs"
    assert exc.value.code == 2 and expected in capsys.readouterr().err
    assert not (tmp_path / "trace").exists()
