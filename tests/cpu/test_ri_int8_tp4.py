# SPDX-License-Identifier: Apache-2.0
"""Run the TP4 AR reader with CPU launch doubles and real shard geometry."""

import json
import sys
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from test_fast_paths import options
from test_ri_int8_prompt import Experts, _emulate, eager, fast, live, probe, ri
from tools import int8_head_910a as head_ops
from tools import ri_int8_tp4_910a as replica


NAME = "ri_int8_tp4_prompt_routes"


def _args(root):
    paths = [root / "experts.so", root / "head.so"]
    for path in paths:
        path.touch()
    args = options("--ri-int8-tp4", *map(str, paths), "--check-fast")
    args.tp_size, args.max_num_batched_tokens = 4, 16
    args.interleave_ids = list(range(16))
    return args


def _score(x, rank):
    # A readily distinguishable complete local vocabulary, not an LM.
    start = rank * 62080
    return torch.arange(start, start + 62080, dtype=torch.float32)[None] + x[:, :1].float()


class _Head(live.FakeHead):
    hidden, vocab = 2048, 62080

    def __init__(self, rank):
        super().__init__()
        self.rank = rank

    def __call__(self, x):
        self.calls += 1
        self.params.setdefault(len(x), (torch.tensor([len(x), 2048]), torch.tensor([len(x), 62080, 2048, 64, 64])))
        return _score(x, self.rank)


def _setup(patch, root, rank, *, group=None, devices="0,1,2,3"):
    patch.setenv("TASK_QUEUE_ENABLE", "0")
    patch.setenv("ASCEND_RT_VISIBLE_DEVICES", devices)
    s = NS(rank=rank, free=replica.MIN_FREE + rank, calls=[], votes=[], fault=None, installing=False, open=0)
    s.args = _args(root)
    s.cfg = fast.configuration(s.args)
    assert s.cfg == {NAME: tuple(s.args.ri_int8_tp4)}
    s.tp = NS(world_size=4, rank_in_group=rank, cpu_group=group if group is not None else object())
    s.dp = NS(world_size=1)
    groups = NS(get_tp_group=lambda: s.tp, get_pp_group=lambda: NS(world_size=1), get_dp_group=lambda: s.dp)
    patch.setitem(sys.modules, "vllm.distributed", groups)
    if group is None:
        patch.setattr(torch.distributed, "get_world_size", lambda g: 4)
        patch.setattr(torch.distributed, "get_rank", lambda g: rank)

        def gather(results, tag, *, group):
            assert len(results) == 4 and group is s.tp.cpu_group
            s.votes.append(None if tag is None else tag[:3])
            results[:] = [tag] * 4
            if tag and tag[0] == s.fault:
                results[2] = None

        patch.setattr(torch.distributed, "all_gather_object", gather)
    npu = NS(
        device_count=lambda: 4,
        current_device=lambda: rank if s.installing else None,
        current_stream=lambda *_: live._Stream(),
        mem_get_info=lambda: (s.free, 32 << 30),
        is_current_stream_capturing=lambda: False,
    )
    patch.setattr(torch, "npu", npu, raising=False)
    patch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    patch.setitem(sys.modules, "ri_int8_tp4_910a", replica)
    runner, layers, proc, head, _, _ = live._install(patch)
    device = NS(type="npu", index=rank)
    for layer in layers:
        layer.moe_config = NS(
            tp_group=s.tp,
            tp_size=4,
            tp_rank=rank,
            dp_size=1,
            pcp_size=1,
            is_sequence_parallel=False,
            experts_per_token=8,
            hidden_dim=2048,
            intermediate_size_per_partition=128,
            num_experts=256,
            has_bias=False,
        )
        layer.w13_weight = live._Shard((256, 256, 2048), device)
        layer.w2_weight = live._Shard((256, 2048, 128), device)
        layer.router = NS(eplb_state=None)
        layer.use_ep = layer.apply_router_weight_on_input = False
        layer.activation = "silu"
    head.weight = live._Shard((62080, 2048), device)
    head.tp_size, head.tp_rank = 4, rank
    head.parallel_mode = NS(name="STANDARD")
    head.num_embeddings = head.org_vocab_size = proc.org_vocab_size = 248320
    head.num_embeddings_per_partition = 62080
    head.shard_indices = NS(org_vocab_start_index=rank * 62080, org_vocab_end_index=(rank + 1) * 62080)

    def expert_factory(gu, down, path, dev):
        assert gu.shape == (256, 256, 2048) and down.shape == (256, 2048, 128) and dev is device
        assert path == s.args.ri_int8_tp4[0]
        s.calls.append("expert")
        if s.fault == "factory" and len(s.calls) == 5:
            raise RuntimeError("simulated packing failure")
        return Experts(128)

    def head_factory(w, path, dev):
        assert w is head.weight and dev is device and path == s.args.ri_int8_tp4[1]
        s.calls.append("head")
        return _Head(rank)

    patch.setattr(sys.modules["int8_experts_910a"], "_check_layer", eager._check_layer)
    patch.setattr(sys.modules["int8_experts_910a"], "Int8Experts", expert_factory)
    patch.setattr(sys.modules["int8_head_910a"], "Int8Head", head_factory)
    patch.setattr(ri, "_record", live._record_guard)

    @contextmanager
    def record(self, grid):
        assert grid.n in (1, 2, 16) and grid.op.width == 128

        def replay():
            n = int(grid.params[0][0])
            assert [p.tolist() for p in grid.params] == [
                [n, 2048],
                [n, 8, 128, 2048, 8, 4],
                [n * 8, 128],
                [n, 8, 128, 2048, 0],
            ]
            grid.out[:n].copy_(_emulate(grid.scratch, n, grid.x, grid.ids, grid.weights))
            if s.fault == "upper" and grid.n == 16:
                grid.scratch[2][8 * n - 1, 127] += 1

        s.open += 1
        try:
            yield replay
        finally:
            s.open -= 1

    @contextmanager
    def record_head(graph):
        def replay():
            assert graph.out.isnan().all()
            graph.out.copy_(_score(graph.x, rank))
            if s.fault == "logits":
                graph.out[0, -1] += 1

        s.open += 1
        try:
            yield replay
        finally:
            s.open -= 1

    patch.setattr(ri.ExpertReplay, "_record", record)
    patch.setattr(ri, "_record_head", record_head)
    s.worker = fast.FastWorker()
    s.worker.rank, s.worker.model_runner = rank, runner
    s.layers, s.head, s.processor = layers, head, proc
    return s


def _start(s):
    s.installing = True
    try:
        assert s.worker.install_fast_910a(s.cfg, True) == s.rank
    finally:
        s.installing = False
    assert s.calls == ["head"] + ["expert"] * 40
    return s.worker._fast_ops[NAME].live


def _stop(s):
    assert s.worker.release_fast_910a() == s.rank
    assert not s.open and s.processor.projection_hook is None
    assert all("apply" not in vars(layer.quant_method) for layer in s.layers)


def test_only_explicit_four_card_ar(monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    args = _args(tmp_path)
    for devices in ("", "0,1,2,3,4,5,6,7", "4,5,6,6", "1,2,3,8", "0,1,2,03", "0,1,2", "-1,2,3,4"):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", devices)
        with pytest.raises(ValueError, match="VISIBLE"):
            fast.configuration(args)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    cfg = fast.configuration(args)
    assert cfg == {NAME: tuple(args.ri_int8_tp4)} and fast.configuration(options()) is None
    for key, val in dict(
        tp_size=8,
        mtp=True,
        check_fast=False,
        ri_int8=args.ri_int8_tp4,
        ri_device_routes=True,
        ri_int8_prompt=True,
        ri_prompt=True,
        ri_gdn=True,
        ri_projection=True,
        check_pair_int8=True,
        ri_bridge=True,
        trace=True,
        pd_role="producer",
        int8_moe=True,
        real=False,
        init_only=True,
        max_num_batched_tokens=17,
        interleave_ids=[1, 2],
        prompt_ids=[0],
        kv_cache_mib=512,
        ri_int8_tp4=[args.ri_int8_tp4[0]] * 2,
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{key: val})))
    for bad, verify in ((cfg, False), ({**cfg, "ri_prompt": True}, True), ({NAME: []}, True)):
        with pytest.raises(ValueError):
            fast.FastWorker().install_fast_910a(bad, verify)


@pytest.mark.parametrize(
    "fault",
    [
        "hbm",
        "device",
        "ep",
        "dp",
        "rank",
        "group",
        "size",
        "vocab",
        "mode",
        "width",
        "down",
        "shared",
        "topk",
        "mtp",
        "factory",
        "preflight",
        "devices",
        "library",
        "install",
    ],
)
def test_all_shards_checked_before_copy_and_reversible_install(monkeypatch, tmp_path, fault):
    s = _setup(monkeypatch, tmp_path, 2)
    last = s.layers[-1]
    s.fault = fault
    if fault == "hbm":
        s.free = replica.MIN_FREE - 1
    elif fault == "device":
        torch.npu.device_count = lambda: 8
    elif fault == "ep":
        last.use_ep = True
    elif fault == "dp":
        s.dp.world_size = 2
    elif fault == "rank":
        last.moe_config.tp_rank = 0
    elif fault == "group":
        last.moe_config.tp_group = NS(**vars(s.tp))
    elif fault == "size":
        s.head.tp_size = 8
    elif fault == "vocab":
        s.head.shard_indices.org_vocab_end_index -= 1
    elif fault == "mode":
        s.head.parallel_mode.name = "PCP_X_TP"
    elif fault == "width":
        last.w13_weight.shape = (256, 128, 2048)
    elif fault == "down":
        last.w2_weight.shape = (256, 2048, 64)
    elif fault == "shared":
        last.quant_method = s.layers[0].quant_method
    elif fault == "topk":
        last.moe_config.experts_per_token = 4
    elif fault == "mtp":
        s.worker.model_runner.speculator = NS()
    elif fault == "library":
        s.cfg[NAME] = (s.args.ri_int8_tp4[0],) * 2
    with pytest.raises((ValueError, RuntimeError)):
        _start(s)
    assert len(s.calls) == {"install": 41, "factory": 5}.get(fault, 0)
    if fault == "devices":
        assert s.votes[-1] == ("devices", (0, 1, 2, 3))
    else:
        assert s.votes[-1] == ((fault,) if fault in ("preflight", "install") else None)
    _stop(s)


def test_full_geometry_and_hbm_floor():
    # Real CPU quantizers on one synthetic TP4 expert shard and vocabulary.
    # Keep memory bounded by discarding the expert tensors before the head.
    gu = torch.zeros((256, 256, 2048), dtype=torch.float16)
    down = torch.zeros((256, 2048, 128), dtype=torch.float16)
    gu[255, 255, 2047], down[255, 2047, 127] = -1, 1
    packed = eager.pack_experts(gu, down)
    assert packed[0][-1, -1, -1, 1, -1, -1] == -127
    assert packed[2][-1, -1, -1, -1, -1, -1] == 127
    experts = sum(t.nbytes for t in packed)
    del gu, down, packed
    weights = torch.zeros((62080, 2048), dtype=torch.float16)
    weights[-1, -1] = 1
    weight, scales = head_ops.pack_weight(weights)
    assert weight[-1, -1, 1, -1, -1] == 127
    assert 40 * experts + weight.nbytes + scales.nbytes == replica.PACKED_BYTES == 8_227_513_600
    assert replica.MIN_FREE == 10_374_997_248


def test_interleaved_requests_and_retained_local_output(monkeypatch, tmp_path):
    s = _setup(monkeypatch, tmp_path, 3)
    model = _start(s)
    previous, saved = None, []
    try:
        for i, length in enumerate((3, 16, 5, 3)):
            for n in (length, 1, 1):
                for j, layer in enumerate(s.layers):
                    x, w, ids = live._case(n, i * 100 + j)
                    y = layer.quant_method.apply(layer, x, w, ids).routed_out
                    assert ri._bitwise_equal(y, live._expected(x, ids, w))
                values = s.processor.projection_hook(s.head, y[-1:], None)
                saved.append((values, _score(y[-1:], 3)))
            _, report = s.worker.fast_stats_910a()
            replies = [
                (
                    k,
                    {
                        NAME: dict(
                            report[NAME],
                            tp_rank=k,
                            visible_id=k,
                            vocab_start=k * 62080,
                            free_before=replica.MIN_FREE + k,
                        )
                    },
                )
                for k in range(4)
            ]
            for field, val in dict(
                vocab_rows=31040,
                tp_rank=2,
                visible_id=7,
                vocab_start=0,
                expert_width=64,
                free_before=123,
                packed_bytes=True,
                prompt_replays=0,
                head_rows=1,
                head_graphs=2,
                head_checked=0,
            ).items():
                bad = deepcopy(replies)
                bad[-1][1][NAME][field] = val
                with pytest.raises(RuntimeError):
                    fast.validate_reports(bad, 4, s.cfg, True, previous, prompt_rows=length, output_rows=3)
            for output in (None, 2, True, 4):
                with pytest.raises(RuntimeError):
                    fast.validate_reports(replies, 4, s.cfg, True, previous, prompt_rows=length, output_rows=output)
            previous = fast.validate_reports(replies, 4, s.cfg, True, previous, prompt_rows=length, output_rows=3)
        assert all(ri._bitwise_equal(got, ref) for got, ref in saved)
        stats = previous[3][NAME]
        assert stats["calls"] == 480 and stats["head_calls"] == 12 and stats["graphs"] == 80
        assert stats["prompt_graphs"] == 40 and stats["prompt_replays"] == 160
        assert stats["expert_shapes"] == {"1": 320, "3": 80, "5": 40, "16": 40}
        assert stats["prompt_changes"] == 3 and stats["route_graphs"] == 2
        assert s.open == 81 and len(s.votes) == 3 + 12 * 41
        assert len({id(g.routes) for g in model.graphs}) == 1
        assert model.graphs[0].graphs[16].scratch[3].shape == (128, 4, 16, 32)
    finally:
        _stop(s)
    assert model.closed and model.graphs[0].routes.closed


@pytest.mark.parametrize("fault", ["upper", "width", "workspace", "shape", "projection", "logits", "rows", "owner"])
def test_no_fallback_for_partial_failure(monkeypatch, tmp_path, fault):
    s = _setup(monkeypatch, tmp_path, 0)
    model = _start(s)
    try:
        x, w, ids = live._case(3)
        owner = s.layers[0]
        reader = model.graphs[0]
        owner.quant_method.apply(owner, x, w, ids)
        s.fault = fault
        if fault == "workspace":
            reader.op.az = torch.zeros((128, 2, 16, 32), dtype=torch.int8)
        if fault == "width":
            reader.op.width = 64
        if fault == "shape":
            reader.op.params[3][1][4] = 4
        with pytest.raises((ValueError, RuntimeError)):
            if fault in ("projection", "logits", "rows", "owner"):
                s.processor.projection_hook(
                    NS() if fault == "owner" else s.head, x if fault == "rows" else x[:1], None
                )
            else:
                owner.quant_method.apply(owner, x, w, ids)
        assert s.votes[-1] == (("projection", 1) if fault == "projection" else None)
        assert model.head_replay.closed or reader.closed
        assert reader.op.calls == (2 if fault == "upper" else 1)
        with pytest.raises(RuntimeError):
            s.worker.fast_stats_910a()
    finally:
        _stop(s)


@pytest.mark.parametrize("synthetic", (True, False))
def test_single_device_shard_selection(monkeypatch, tmp_path, capsys, synthetic):
    s = _setup(monkeypatch, tmp_path, 0)
    monkeypatch.setattr(probe.check_environment, "check", lambda *, device: None)
    torch.npu.device_count = lambda: 1
    torch.npu.set_device = lambda *_: None
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    loads = []

    def load(*args):
        loads.append(args)
        return (None, None)

    monkeypatch.setattr(probe.probe_int8_moe, "load_shard", load)
    monkeypatch.setattr(probe.probe_fused_moe_910a, "synthetic_shard", load)
    monkeypatch.setattr(probe.probe_int8_moe, "Int8Experts", lambda *_: Experts(128))
    args = ["probe", "--tp-size", "4", "--int8-moe", s.args.ri_int8_tp4[0]]
    monkeypatch.setattr(sys, "argv", args + (["--synthetic"] if synthetic else ["--model", str(tmp_path)]))
    probe.main()
    tag, data = capsys.readouterr().out.split(maxsplit=1)
    stats = json.loads(data)
    assert stats["tp"] == 4 and stats["rank"] == 0 and stats["synthetic"] is synthetic
    assert tag == "RI_INT8_PROMPT_OK" and stats["calls"] == 91 and stats["rejected"] == 5
    assert len(loads) == 1 and s.open == 0
    if synthetic:
        assert loads[0][0] == 4 and loads[0][1].initial_seed() == 918
    else:
        assert loads == [(tmp_path, 0, 4, 0)]
