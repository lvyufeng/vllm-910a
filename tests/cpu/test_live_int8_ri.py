# SPDX-License-Identifier: Apache-2.0
"""CPU simulations for live TP8 W8A8 expert/head RI attachment and cleanup."""

import ctypes as ct
import sys
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from tools import ri_int8_910a as ri


class _Stream:
    def __init__(self, handle=100):
        self.npu_stream = handle

    def synchronize(self):
        return None


class _State:
    def __init__(self):
        self.calls = []
        self.stream_sims = {}
        self.models = {}
        self.next_id = 0
        self.tamper = None

    def new_id(self):
        self.next_id += 1
        return self.next_id


def _acl(state):
    def assign(ptr, value):
        ct.cast(ptr, ct.POINTER(ct.c_void_p)).contents.value = value

    def call(name, *args):
        state.calls.append(name)
        if name == "aclrtCreateStreamWithConfig":
            assign(args[0], state.new_id())
        elif name == "aclmdlRIBuildBegin":
            assign(args[0], state.new_id())
        elif name == "aclmdlRIBindStream":
            state.models[args[0].value] = args[1].value
        elif name == "aclmdlRIExecuteAsync":
            state.stream_sims[state.models[args[0].value]]()
        elif name == "aclmdlRIDestroy":
            state.models.pop(args[0].value, None)
        elif name == "aclrtDestroyStream":
            state.stream_sims.pop(args[0].value, None)

    return call


def _expected(x, ids, weights):
    w = weights.float()
    scale = (w * (ids.float() + 1)).sum(-1, keepdim=True) * 0.001
    return (x.float() * scale + w.sum(-1, keepdim=True)).half()


def _case(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2048, generator=gen).half()
    ids = torch.stack([torch.randperm(256, generator=gen)[:8] for _ in range(n)]).to(torch.int32)
    weights = torch.randn(n, 8, generator=gen).softmax(-1).half()
    return x, weights, ids


class _Shard:
    def __init__(self, shape, device):
        self.shape = shape
        self.dtype = torch.float16
        self.device = device

    def detach(self):
        return self

    def cpu(self):
        return self


class FakeExperts:
    def __init__(self, device=torch.device("cpu"), width=64):
        self.device = device
        self.width = width
        self.packed = tuple(torch.zeros(2, dtype=torch.int8) for _ in range(4))
        self.xz = torch.zeros((16, 64, 16, 32), dtype=torch.int8)
        self.sx = torch.zeros((16, 8), dtype=torch.float32)
        self.act = torch.empty((128, 64), dtype=torch.float16)
        self.az = torch.zeros((128, 2, 16, 32), dtype=torch.int8)
        self.sa = torch.zeros((128, 8), dtype=torch.float32)
        self.params = {}
        self.stream = _Stream()
        self.lib = NS(moe_record_bytes=lambda: 32, moe_record=lambda *a: 0)
        self.calls = 0

    def __call__(self, x, topk_weights, topk_ids):
        self.calls += 1
        if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.float16:
            raise ValueError("expected [T,2048] FP16 activations")
        if any(t.device != self.device for t in (x, topk_weights, topk_ids)):
            raise ValueError("all expert inputs must be on the same device")
        if topk_ids.shape != (len(x), 8) or topk_weights.shape != (len(x), 8):
            raise ValueError("expected [T,8] routing IDs and weights")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected integer expert IDs")
        if topk_weights.dtype not in (torch.float16, torch.float32):
            raise ValueError("expected FP16/FP32 routing weights")
        host = topk_ids.detach().cpu()
        if ((host < 0) | (host >= 256)).any():
            raise ValueError("expert ID outside [0, 256)")
        if not torch.isfinite(topk_weights.detach().cpu().half()).all():
            raise ValueError("non-finite FP16 routing weights")
        n = len(x)
        self.params.setdefault(n, tuple(torch.tensor(v, dtype=torch.int32) for v in ([n, 2048], [n, 8], [n], [n])))
        for t in (self.xz, self.sx, self.act, self.az, self.sa):
            t.fill_(1)
        return _expected(x, topk_ids, topk_weights.half())


class FakeHead:
    hidden, vocab = 32, 64
    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0
        self.stream = _Stream()
        self.weight = torch.ones(64, 32, dtype=torch.int8)
        self.scales = torch.ones(64, dtype=torch.float16)
        self.az = torch.zeros((1, 16, 32), dtype=torch.int8)
        self.sx = torch.zeros((16, 8), dtype=torch.float32)
        self.params = {}
        self.lib = NS(head_record_bytes=lambda: 96, head_record=lambda *a: 0)

    def __call__(self, x):
        self.calls += 1
        self.params.setdefault(len(x), (torch.tensor([len(x), 32]),))
        self.az.fill_(1)
        self.sx.fill_(1)
        return torch.cat((x.float(), -x.float()), 1)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    state = _State()
    torch_npu = ModuleType("torch_npu")
    torch_npu.npu = NS(get_soc_version=lambda: 102)
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    npu = NS(
        current_device=lambda: None,
        current_stream=lambda *d: NS(npu_stream=100),
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(ri, "_Acl", lambda: _acl(state))

    def record_experts(lib, commands, n, width, tensors, stream):
        state.calls.append("moe_record")
        x, ids, weights = tensors[:3]
        packed, scratch, out, params = tensors[3:7], tensors[7:12], tensors[12], tensors[13:]
        assert (width, len(packed), len(scratch), len(params)) == (64, 4, 5, 4)
        assert weights.dtype == torch.float16 and ids.dtype == torch.int32
        assert all(t.dtype == torch.float16 for t in (x, weights))
        assert all(t.device == torch.device("cpu") for t in tensors)

        def simulate():
            assert not any(t.any() for t in scratch), "scratch was not zeroed before replay"
            assert (out == -1024).all()
            for t in scratch:
                t.fill_(1)
            value = _expected(x, ids, weights)
            out.copy_(value if state.tamper is None else state.tamper(value))

        state.stream_sims[stream] = simulate

    monkeypatch.setattr(ri, "_record_experts", record_experts)

    @contextmanager
    def record_head(graph):
        state.calls.append("head_record")
        first = True

        def simulate():
            nonlocal first
            if first:
                assert graph.out.isnan().all()
                assert not graph.op.az.any() and not graph.op.sx.any()
                first = False
            graph.op.az.fill_(1)
            graph.op.sx.fill_(1)
            value = torch.cat((graph.x.float(), -graph.x.float()), 1)
            graph.out.copy_(value if state.tamper is None else state.tamper(value))

        # Build a real model_ri lifetime for the same fake ACL.
        outer = _acl(state)

        def record(stream):
            state.stream_sims[stream] = simulate

        with ri.model_ri(outer, record, graph.op.stream, sync_each=False) as execute:
            yield execute

    monkeypatch.setattr(ri, "_record_head", record_head)
    return state


def _install(monkeypatch, verify=False, fail_at=None):
    device = NS(type="npu", index=None)
    experts, heads = [], []
    installed_count = 0

    def expert_factory(weight, other, library, dev):
        nonlocal installed_count
        if fail_at is not None and installed_count == fail_at:
            raise RuntimeError("expert construction failed")
        installed_count += 1
        op = FakeExperts()
        experts.append(op)
        return op

    def head_factory(weight, library, dev):
        op = FakeHead()
        heads.append(op)
        return op

    experts_mod = ModuleType("int8_experts_910a")
    experts_mod.Int8Experts = expert_factory
    experts_mod._check_layer = lambda *a: None
    head_mod = ModuleType("int8_head_910a")
    head_mod.Int8Head = head_factory
    monkeypatch.setitem(sys.modules, "int8_experts_910a", experts_mod)
    monkeypatch.setitem(sys.modules, "int8_head_910a", head_mod)
    route_mod = ModuleType("qwen4_trace")
    route_mod._dispatch_owner = lambda mlp: mlp
    monkeypatch.setitem(sys.modules, "qwen4_trace", route_mod)

    class Quant:
        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return Result(_expected(x, topk_ids, topk_weights.half()), None)

    class Result:
        def __init__(self, routed_out, expert_tokens):
            self.routed_out = routed_out
            self.expert_tokens = expert_tokens

    for name in ("vllm_ascend", "vllm_ascend.ops", "vllm_ascend.ops.fused_moe"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    routed = ModuleType("vllm_ascend.ops.fused_moe.routed_experts")
    routed.AscendUnquantizedFusedMoEMethod = Quant
    routed.FusedExpertsResult = Result
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.routed_experts", routed)

    layers = []
    for _ in range(40):
        layer = NS(
            quant_method=Quant(),
            w13_weight=_Shard((256, 128, 2048), device),
            w2_weight=_Shard((256, 2048, 64), device),
        )
        layers.append(layer)
    head = NS(
        weight=_Shard((31040, 2048), device),
        bias=None,
        tp_size=8,
        projection_hook=None,
    )
    processor = NS(projection_hook=None)
    model = NS(model=NS(layers=[NS(mlp=layer) for layer in layers]), lm_head=head, logits_processor=processor)
    runner = NS(get_model=lambda: model, speculator=None)
    return runner, layers, processor, head, experts, heads


def _attach(stack, runner, tmp_path, verify):
    expert = tmp_path / "moe.so"
    head = tmp_path / "head.so"
    expert.write_bytes(b"")
    head.write_bytes(b"")
    return ri.attach(stack, runner, str(expert), str(head), verify)


def test_live_attach_verifies_first_graph_then_reuses_without_eager(rig, monkeypatch, tmp_path):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    stack = ExitStack()
    live = _attach(stack, runner, tmp_path, False)
    assert len(experts) == 40 and len(heads) == 1
    for i, layer in enumerate(layers):
        x, weights, ids = _case(2, seed=i)
        out = layer.quant_method.apply(layer, x, weights.float(), ids, None, None).routed_out
        assert torch.equal(out, _expected(x, ids, weights.half()))
    hidden = torch.randn(2, 32, generator=torch.Generator().manual_seed(3)).half()
    scores = processor.projection_hook(head, hidden, None)
    assert scores.shape == (2, 64) and scores.dtype == torch.float32
    stats = live.stats()
    assert stats == dict(
        calls=40,
        verify_calls=40,
        layers=40,
        graphs=40,
        first_checks=40,
        head_calls=1,
        head_checked=1,
        head_graphs=1,
        rows=80,
        head_rows=2,
        fallbacks=0,
    )
    assert all(type(value) is int for value in stats.values())
    assert all(op.calls == 1 for op in experts) and heads[0].calls == 1

    layer = layers[0]
    x, weights, ids = _case(2, seed=8)
    again = layer.quant_method.apply(layer, x, weights, ids, None, None).routed_out
    assert torch.equal(again, _expected(x, ids, weights))
    assert experts[0].calls == 1
    scores = processor.projection_hook(head, hidden, None)
    assert torch.equal(scores, torch.cat((hidden.float(), -hidden.float()), 1))
    assert heads[0].calls == 1
    after = live.stats()
    assert after["calls"] == 41 and after["verify_calls"] == 40 and after["head_calls"] == 2

    stack.close()
    stack.close()
    assert live.closed and processor.projection_hook is None
    assert all("apply" not in vars(layer.quant_method) for layer in layers)
    result = layers[0].quant_method.apply(layers[0], x, weights, ids, None, None)
    assert torch.equal(result.routed_out, _expected(x, ids, weights.half()))


def test_verify_checks_every_route_call_and_mismatch_fails_closed(rig, monkeypatch, tmp_path):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    stack = ExitStack()
    live = _attach(stack, runner, tmp_path, True)
    layer = layers[2]
    x, weights, ids = _case(1, seed=9)
    out = layer.quant_method.apply(layer, x, weights.float(), ids, None, None).routed_out
    assert torch.equal(out, _expected(x, ids, weights.half()))
    assert experts[2].calls == 1  # eager reference for the first call
    out = layer.quant_method.apply(layer, x, weights.float(), ids, None, None).routed_out
    assert experts[2].calls == 2  # verification repeats eager on every call
    assert live.stats()["verify_calls"] == 2 and live.stats()["first_checks"] == 1
    assert live.stats()["layers"] == 1

    hidden = torch.randn(1, 32, generator=torch.Generator().manual_seed(4)).half()
    scores = processor.projection_hook(head, hidden, None)
    assert torch.equal(scores, torch.cat((hidden.float(), -hidden.float()), 1))
    assert heads[0].calls == 1 and live.stats()["head_checked"] == 1
    scores = processor.projection_hook(head, hidden, None)
    assert torch.equal(scores, torch.cat((hidden.float(), -hidden.float()), 1))
    assert heads[0].calls == 2 and live.stats()["head_checked"] == 2

    rig.tamper = lambda value: value + 1
    x, weights, ids = _case(2, seed=10)
    with pytest.raises(RuntimeError, match="bitwise"):
        layers[3].quant_method.apply(layers[3], x, weights, ids, None, None)
    assert live.graphs[3].closed
    stack.close()
    assert live.closed and processor.projection_hook is None


def test_invalid_routes_do_not_build_graphs_and_fallbacks_stay_original(rig, monkeypatch, tmp_path):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    stack = ExitStack()
    live = _attach(stack, runner, tmp_path, False)
    layer = layers[1]
    x, weights, ids = _case(2, seed=11)
    bad = ids.clone()
    bad[0, 0] = 256
    before = len(rig.calls)
    with pytest.raises(ValueError, match="expert ID outside"):
        layer.quant_method.apply(layer, x, weights, bad, None, None)
    assert len(rig.calls) == before and live.stats()["graphs"] == 0 and experts[1].calls == 0
    bad = ids.clone()
    bad[1, 7] = -1
    with pytest.raises(ValueError, match="expert ID outside"):
        layer.quant_method.apply(layer, x, weights, bad, None, None)
    nan_weights = weights.clone()
    nan_weights[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        layer.quant_method.apply(layer, x, nan_weights, ids, None, None)
    with pytest.raises(ValueError, match=r"\[T,2048\]"):
        layer.quant_method.apply(layer, x.float(), weights, ids, None, None)
    assert experts[1].calls == 0 and live.stats()["graphs"] == 0

    many = torch.zeros(17, 2048, dtype=torch.float16)
    ids17 = torch.zeros(17, 8, dtype=torch.int32)
    weights17 = torch.zeros(17, 8, dtype=torch.float16)
    weights17[0, 0] = 1
    result = layer.quant_method.apply(layer, many, weights17, ids17, None, None)
    assert result.routed_out.shape == (17, 2048)
    assert live.stats()["fallbacks"] == 1 and experts[1].calls == 0
    long_head = torch.zeros(17, 32, dtype=torch.float16)
    scores = processor.projection_hook(head, long_head, None)
    assert scores.shape == (17, 64) and live.stats()["fallbacks"] == 2
    stack.close()


def test_fp32_routing_weights_are_staged_as_fp16_and_stream_change_rejected(rig, monkeypatch, tmp_path):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    stack = ExitStack()
    live = _attach(stack, runner, tmp_path, False)
    layer = layers[0]
    x, weights, ids = _case(2, seed=12)
    out = layer.quant_method.apply(layer, x, weights.float(), ids, None, None).routed_out
    assert torch.equal(out, _expected(x, ids, weights.half()))
    entry = next(iter(live.graphs[0].graphs.values()))
    assert entry.weights.dtype == torch.float16
    assert entry.ids.dtype == torch.int32 and entry.x.dtype == torch.float16
    assert entry.weights.data_ptr() != weights.data_ptr()
    assert entry.x.data_ptr() != x.data_ptr()
    monkeypatch.setattr(torch.npu, "current_stream", lambda *d: NS(npu_stream=101))
    with pytest.raises(RuntimeError, match="stream changed"):
        layer.quant_method.apply(layer, x, weights, ids, None, None)
    assert not live.graphs[0].closed
    monkeypatch.setattr(torch.npu, "current_stream", lambda *d: NS(npu_stream=100))
    out = layer.quant_method.apply(layer, x, weights, ids, None, None).routed_out
    assert torch.equal(out, _expected(x, ids, weights.half()))
    stack.close()
    assert live.closed and live.graphs[0].closed and processor.projection_hook is None
    assert "apply" not in vars(layer.quant_method)
    restored = layer.quant_method.apply(layer, x, weights, ids, None, None)
    assert torch.equal(restored.routed_out, _expected(x, ids, weights.half()))


@pytest.mark.parametrize("in_place", [False, True])
def test_expert_storage_replacement_is_rejected(rig, monkeypatch, tmp_path, in_place):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    stack = ExitStack()
    live = _attach(stack, runner, tmp_path, False)
    layer = layers[0]
    x, weights, ids = _case(2, seed=13)
    layer.quant_method.apply(layer, x, weights, ids, None, None)
    if in_place:
        experts[0].packed[0].data = experts[0].packed[0].clone()
    else:
        experts[0].packed = tuple(t.clone() for t in experts[0].packed)
    with pytest.raises(RuntimeError, match="storage changed"):
        layer.quant_method.apply(layer, x, weights, ids, None, None)
    assert live.graphs[0].closed
    stack.close()


def test_partial_attach_failure_restores_nothing_and_rejects_bad_workers(rig, monkeypatch, tmp_path):
    runner, layers, processor, head, experts, heads = _install(monkeypatch, fail_at=7)
    stack = ExitStack()
    with pytest.raises(RuntimeError, match="expert construction failed"):
        _attach(stack, runner, tmp_path, False)
    assert len(experts) == 7 and len(heads) == 1
    assert processor.projection_hook is None
    assert all("apply" not in vars(layer.quant_method) for layer in layers)
    stack.close()
    assert all("apply" not in vars(layer.quant_method) for layer in layers)

    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    processor.projection_hook = object()
    with pytest.raises(ValueError, match="free Ascend projection hook"):
        _attach(stack, runner, tmp_path, False)
    assert len(experts) == 0 and len(heads) == 0
    processor.projection_hook = None
    runner.speculator = NS(model=object())
    with pytest.raises(ValueError, match="speculative"):
        _attach(stack, runner, tmp_path, False)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    with pytest.raises(RuntimeError, match="TASK_QUEUE_ENABLE"):
        _attach(ExitStack(), NS(get_model=lambda: None), tmp_path, False)


def _draft(runner):
    from copy import deepcopy

    target = runner.get_model()
    layer = deepcopy(target.model.layers[0])
    draft = NS(model=NS(layers=[layer]), lm_head=target.lm_head, logits_processor=NS(projection_hook=None))
    runner.speculator = NS(model=draft, num_speculative_steps=1, use_local_argmax_reduction=False)
    return draft


def test_mtp_shared_head_preserves_separate_buffers_and_restores_both(rig, monkeypatch):
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    draft = _draft(runner)
    owner = draft.model.layers[0].mlp
    with ExitStack() as stack:
        live = ri.attach_mtp(stack, runner, "experts.so", "head.so", True)
        assert len(experts) == 41 and len(heads) == 2
        assert (
            head.projection_hook is None and processor.projection_hook is not draft.logits_processor.projection_hook
        )
        for i, (layer, proc) in enumerate(((layers[0], processor), (owner, draft.logits_processor)) * 2):
            x, weights, ids = _case(2, seed=34 + i)
            value = layer.quant_method.apply(layer, x, weights, ids, None, None).routed_out
            assert torch.equal(value, _expected(x, ids, weights))
            logits = proc.projection_hook(head, x[:, :32], None)
            assert torch.equal(logits[:, :32], x[:, :32].float())
        a, b = (branch.head_replay.graphs[2][0] for branch in (live.target, live.draft))
        assert a.x.data_ptr() != b.x.data_ptr() and a.out.data_ptr() != b.out.data_ptr()
        stats = live.stats()
        for prefix in ("", "draft_"):
            assert stats[prefix + "verify_calls"] == stats[prefix + "head_checked"] == 2
            assert stats[prefix + "graphs"] == stats[prefix + "head_graphs"] == 1
    assert processor.projection_hook is draft.logits_processor.projection_hook is None
    assert all("apply" not in vars(layer.quant_method) for layer in [*layers, owner])
    assert not rig.models


def test_draft_install_failure_unwinds_target_immediately(rig, monkeypatch):
    runner, layers, processor, head, _, _ = _install(monkeypatch, fail_at=40)
    draft = _draft(runner)
    with ExitStack() as stack:
        with pytest.raises(RuntimeError, match="expert construction failed"):
            ri.attach_mtp(stack, runner, "experts.so", "head.so", True)
        assert processor.projection_hook is draft.logits_processor.projection_hook is None
        assert all("apply" not in vars(layer.quant_method) for layer in layers)
        draft.lm_head = object()
        with pytest.raises(ValueError, match="shared vocabulary"):
            ri.attach_mtp(stack, runner, "experts.so", "head.so", True)
        draft.lm_head = head
        runner.speculator.use_local_argmax_reduction = True
        with pytest.raises(ValueError, match="k=1"):
            ri.attach_mtp(stack, runner, "experts.so", "head.so", True)


@contextmanager
def _record_guard(region):
    region.compute()
    yield region.compute


@pytest.mark.parametrize("verify", [True, False])
def test_device_routes_share_only_same_model_and_shape(rig, monkeypatch, verify):
    monkeypatch.setattr(ri, "_record", _record_guard)
    runner, layers, processor, head, experts, heads = _install(monkeypatch)
    draft = _draft(runner)
    with ExitStack() as stack:
        live = ri.attach_mtp(stack, runner, "experts.so", "head.so", verify, device_routes=True)
        readers = live.target.graphs
        target = readers[0].routes
        proposal = live.draft.graphs[0].routes
        assert all(g.routes is target for g in readers) and target is not proposal
        saved = []
        for j, n in enumerate((1, 2, 5, 2, 1)):
            for i, layer in enumerate([*layers, draft.model.layers[0].mlp]):
                x, w, ids = _case(n, 100 * j + i)
                # Include a strided slice and non-representable FP32 weights.
                w = torch.stack((w.float() + 0.000124, w.float()), -1)[..., 0]
                ids = torch.stack((ids, ids + 256), -1)[..., 0]
                result = layer.quant_method.apply(layer, x, w, ids, None, None).routed_out
                reader = layer.quant_method.apply.graph
                bank = target if i < 40 else proposal
                region, _ = bank.graphs[n]
                assert reader.graphs[n].ids is region.ids and reader.graphs[n].weights is region.weights
                assert region.ids.is_contiguous() and region.weights.is_contiguous()
                saved.append((result, _expected(x, ids, w.half())))
        assert all(ri._bitwise_equal(result, want) for result, want in saved)
        assert target.graphs[2][0].ids.data_ptr() != proposal.graphs[2][0].ids.data_ptr()
        stats = live.stats()
        for p, count in (("", 40), ("draft_", 1)):
            assert stats[p + "route_graphs"] == 3
            assert stats[p + "route_rows"] == count * 11
            assert stats[p + "route_checks"] == count * 5
            assert stats[p + "route_audits"] == stats[p + "verify_calls"] == count * (5 if verify else 3)
    assert target.closed and proposal.closed and not target.graphs and not proposal.graphs
    assert not rig.models and not rig.stream_sims
    assert processor.projection_hook is draft.logits_processor.projection_hook is None


@pytest.mark.parametrize("invalid", [-1, 256, 2**31 - 1, 2**32, -65520.0, 65520.0, float("nan"), float("inf")])
def test_bad_routes_never_enter_eager_or_raw_experts(rig, invalid):
    op = FakeExperts()
    with ExitStack() as stack:
        guard = ri.DeviceRoutes(op.device, record=_record_guard)
        stack.callback(guard.close)
        graph = ri.ExpertReplay(op, routes=guard)
        stack.callback(graph.close)
        x, w, ids = _case(2)
        w = w.float()
        bad_ids = ids.long() if invalid == 2**32 else ids.clone()
        bad_w = w.clone()
        (bad_ids if isinstance(invalid, int) else bad_w)[-1, 7] = invalid
        for _ in range(2):
            before = op.calls, graph.calls, guard.calls, list(rig.calls)
            with pytest.raises(ValueError, match="[Dd]evice route"):
                graph(x, bad_w, bad_ids)
            assert (op.calls, graph.calls, guard.calls, rig.calls) == before
            assert ri._bitwise_equal(graph(x, w, ids), _expected(x, ids, w.half()))
        assert graph.checked == guard.audits == op.calls == 1


@pytest.mark.parametrize("name", ["raw", "ids", "weights", "valid"])
def test_guard_rejects_rebound_or_stale_buffers(rig, name):
    _, w, ids = _case(2)
    with ExitStack() as stack:
        guard = ri.DeviceRoutes(ids.device, record=_record_guard)
        stack.callback(guard.close)
        guard.stage(ids, w, True)
        region, _ = guard.graphs[2]
        guard.graphs[2] = region, lambda: None
        with pytest.raises(ValueError, match="Invalid INT8 device route"):
            guard.stage(ids, w, False)
        assert guard.calls == 1
        t = getattr(region, name)
        t.data = t.clone()
        with pytest.raises(RuntimeError, match="storage changed"):
            guard.stage(ids, w, False)
    with pytest.raises(RuntimeError, match="Closed"):
        guard.stage(ids, w, True)


def test_fast_reuse_only_reads_a_scalar_before_expert_launch(rig, monkeypatch):
    op = FakeExperts()
    with ExitStack() as stack:
        guard = ri.DeviceRoutes(op.device, record=_record_guard)
        stack.callback(guard.close)
        graph = ri.ExpertReplay(op, routes=guard)
        stack.callback(graph.close)
        graph(*_case(2))
        x, w, ids = _case(2, seed=222)
        orig = torch.Tensor.item
        calls = []

        def item(t):
            calls.append(t.shape)
            return orig(t)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "cpu", lambda _: pytest.fail("unexpected tensor readback"))
            patch.setattr(torch.Tensor, "item", item)
            actual = graph(x, w, ids)
        assert calls == [torch.Size([])]
        assert ri._bitwise_equal(actual, _expected(x, ids, w))
        assert guard.calls == 2 and guard.audits == 1


def test_route_probe_covers_invalid_guards_and_buffer_reuse(rig, monkeypatch):
    from tools.probe_ri_int8_910a import check_routes

    monkeypatch.setattr(ri, "_record", _record_guard)
    op = FakeExperts()
    assert check_routes(op) == dict(
        route_checks=30, route_rows=162, route_graphs=5, route_audits=30, rejected=30, expert_checks=30
    )
    assert op.calls == 30 and not rig.models
