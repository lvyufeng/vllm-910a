# SPDX-License-Identifier: Apache-2.0
"""Check the fixed-grid W8A8 reader independently of CANN and model weights."""

import ctypes as ct
import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import test_live_int8_ri as live
from test_fast_paths import options
from test_live_int8_ri import rig  # noqa: F401
from tools import fast_worker_910a as fast
from tools import int8_experts_910a as eager
from tools import probe_ri_int8_prompt_910a as probe
from tools import ri_int8_prompt_910a as prompt


ri = prompt.ri


def _emulate(buffers, n, x, ids, weights):
    # No 910A arithmetic here: generate distinct per-token / per-slot values
    # in the exact lanes consumed by the four launchers. Do not touch padding.
    xz, sx, act, az, sa = buffers
    xz[:n, :, 0].copy_((x[:n] * 10).view(n, 64, 32).to(torch.int8))
    sx[:n].copy_(x[:n, :8])
    act[: 8 * n].copy_(ids[:n].reshape(-1, 1))
    az[: 8 * n, :, 0].copy_((weights[:n] * 50).reshape(-1, 1, 1).to(torch.int8))
    sa[: 8 * n].copy_(weights[:n].reshape(-1, 1))
    return live._expected(x[:n], ids[:n], weights[:n])


class Experts(live.FakeExperts):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.act = torch.empty((128, width), dtype=torch.float16)
        self.az = torch.zeros((128, width // 32, 16, 32), dtype=torch.int8)
        self.lib.moe_run = lambda *args: 0

    def __call__(self, x, weights, ids):
        self.calls += 1
        # Produce real ABI metadata using the unmodified eager chunk builder.
        eager._check_routes(x, weights, ids, self.device)
        eager.Int8Experts._chunk(self, x, ids, weights.half(), torch.empty_like(x))
        return _emulate((self.xz, self.sx, self.act, self.az, self.sa), len(x), x, ids, weights.half())


@pytest.fixture
def lab(rig, monkeypatch):  # noqa: F811
    monkeypatch.setattr(ri, "_record", live._record_guard)
    state = NS(fault=None, grids=[], lengths=[], votes=[], acl=rig)
    exact = ri._record_experts

    def record(lib, commands, rows, width, buffers, stream):
        if rows != 16:
            assert rows in (1, 2)
            return exact(lib, commands, rows, width, buffers, stream)
        assert width in (64, 128) and len(buffers) == 17
        x, ids, weights = buffers[:3]
        scratch, out = buffers[7:12], buffers[12]
        px, pg, pa, pd = buffers[13:]
        state.grids.append(tuple(t.data_ptr() for t in buffers))
        if state.fault == "record":
            raise RuntimeError("simulated recording error")
        if state.fault == "record-id":
            ids[0, 0] ^= 1
        if state.fault == "record-param":
            pa[0] = 128

        def replay():
            n = int(px[0])
            assert 3 <= n <= 16 and px.tolist() == [n, 2048]
            assert pg.tolist() == [n, 8, width, 2048, width // 16, 4] and pa.tolist() == [8 * n, width]
            assert pd.tolist() == [n, 8, width, 2048, 0]
            assert 0 <= ids.min() and ids.max() < 256 and weights.isfinite().all()
            assert all(not t[n:].any() for t in (x, weights, ids))
            state.lengths.append(n)
            if state.fault == "skip":
                return
            end = 16 if state.fault == "stale-full" else n
            out[:end].copy_(_emulate(scratch, end, x, ids, weights))
            if state.fault == "padding":
                weights[-1, -1] = 1
            if state.fault == "lane":
                scratch[3][1, 0, 1, 0] = 0
            if state.fault == "miss":
                scratch[0][1, 0, 0, 0] = -128
            if state.fault == "stale":
                ids[0, 1] ^= 1
            if state.fault == "post-param":
                pd[0] += 1
            if isinstance(state.fault, int):
                t = (*scratch, out)[state.fault]
                t.view(torch.uint8).reshape(-1)[0] ^= 1

        rig.stream_sims[stream] = replay
        return (ct.c_void_p * 17)(*(t.data_ptr() for t in buffers))

    def vote(tag):
        state.votes.append(None if tag is None else tag[:3])
        return tag is not None and state.fault != "peer"

    state.vote = vote
    monkeypatch.setattr(ri, "_record_experts", record)
    monkeypatch.setattr(prompt, "worker_vote", lambda: vote)
    with ExitStack() as stack:
        state.bank = ri.DeviceRoutes(torch.device("cpu"), fixed_prompt=True)
        stack.callback(state.bank.close)
        state.reader = prompt.FixedPromptExpert(Experts(), True, routes=state.bank, site=4, vote=vote)
        stack.callback(state.reader.close)
        yield state
    assert not rig.models and not rig.stream_sims


def test_preflight_exercises_every_length_and_reuses_one_recording(lab):
    op = Experts()
    stats = probe.check_grid(op)
    assert len(lab.grids) == 1 and len(lab.lengths) == 81
    assert lab.lengths[:6] == [3] * 5 + [16] and lab.lengths[-6:] == [3] * 6
    assert op.calls == stats["calls"] == 91 and stats["rejected"] == 5
    assert stats["expert_shapes"] == {str(i): 11 if i == 3 else 10 if i == 16 else 5 for i in range(1, 17)}
    assert stats["prompt_changes"] == 15 and stats["prompt_tail_checks"] == 71
    assert not lab.acl.models


def test_one_grid_has_no_live_aliases_and_only_decode_uses_smaller_grids(lab):
    reader = lab.reader
    saved = []
    for step, n in enumerate((16, 2, 3, 3, 1, 5, 16, 1)):
        x, w, ids = live._case(n, 13 + step)
        w = torch.stack((w.float() + 0.00017, w.float()), -1)[..., 0]
        ids = torch.stack((ids, ids + 256), -1)[..., 0]
        x = torch.stack((x, -x), -1)[..., 0]
        result = reader(x, w, ids)
        expected = live._expected(x, ids, w.half())
        assert result.shape == x.shape and ri._bitwise_equal(result, expected)
        saved.append((result, expected))
        grid = reader.graphs[16]
        assert grid.ids is lab.bank.graphs[16][0].ids
        assert not set(lab.grids[0]) & {
            t.data_ptr() for t in (result, x, w, ids, *grid.eager_scratch(), *reader.op.params[n])
        }
        if n > 2:
            assert tuple(t.data_ptr() for t in grid.tensors) == lab.grids[0]
            assert all((t[end:] == -128).all() for t, end in grid.writes(n))
        x.zero_()
        w.zero_()
        ids.zero_()
    assert all(ri._bitwise_equal(output, ref) for output, ref in saved)
    assert reader.graphs.keys() == lab.bank.graphs.keys() == {1, 2, 16}
    assert lab.lengths == [16, 3, 3, 5, 16] and len(lab.grids) == 1
    assert (reader.calls, reader.first_checked, reader.checked, reader.changes) == (8, 3, 8, 3)
    assert lab.votes == [(4, i, n) for i, n in enumerate((16, 2, 3, 3, 1, 5, 16, 1), 1)]


@pytest.mark.parametrize(
    "fault",
    [
        "record",
        "record-id",
        "record-param",
        "post-param",
        "skip",
        "stale-full",
        "padding",
        "lane",
        "miss",
        "stale",
        "peer",
        *range(6),
    ],
)
def test_incomplete_or_stale_replay_is_never_returned(lab, fault):
    lab.fault = fault
    with pytest.raises(RuntimeError):
        lab.reader(*live._case(5))
    assert lab.votes == [(4, 1, 5) if fault == "peer" else None]
    assert len(lab.lengths) == int(not str(fault).startswith("record"))
    assert lab.reader.closed and not lab.reader.graphs and not lab.reader.shapes and not lab.acl.models


@pytest.mark.parametrize(
    "fault", ["x", "scratch", "table", "shape", "bank", "stream", "weight", "id", "length", "unchecked"]
)
def test_reject_before_reusing_untrusted_storage(lab, fault):
    reader = lab.reader
    reader(*live._case(3))
    grid = reader.graphs[16]
    args = list(live._case(16))
    if fault == "x":
        grid.x = grid.x.clone()
    if fault == "scratch":
        grid.scratch[2].data = grid.scratch[2].clone()
    if fault == "table":
        grid.pointers[0] = grid.pointers[1]
    if fault == "shape":
        reader.op.params[3][1][2] = 128
        args = list(live._case(3))
    if fault == "bank":
        lab.bank.graphs[16][0].ids = torch.zeros_like(grid.ids)
    if fault == "stream":
        reader.stream.npu_stream += 1
    if fault == "weight":
        args[1] = args[1].float()
        args[1][-1, -1] = 65520
    if fault == "id":
        args[2][-1, -1] = -1
    if fault == "length":
        args = live._case(17)
    if fault == "unchecked":
        reader.verify = False
    with pytest.raises((ValueError, RuntimeError)):
        reader(*args)
    assert lab.votes[-1] is None and lab.lengths == [3]
    assert reader.closed and not reader.graphs and not lab.acl.models


def test_route_bank_modes_cannot_be_mixed(lab):
    with pytest.raises(ValueError):
        ri.ExpertReplay(Experts(), True, routes=lab.bank)
    with pytest.raises(RuntimeError):
        _, w, ids = live._case(3)
        lab.bank.stage(ids, w, False)
    with pytest.raises(ValueError):
        prompt.FixedPromptExpert(Experts(), False, routes=lab.bank, site=0, vote=lab.vote)
    with pytest.raises(ValueError):
        prompt.FixedPromptExpert(
            Experts(), True, routes=ri.DeviceRoutes(torch.device("cpu")), site=0, vote=lab.vote
        )


def _args(tmp_path, *, draft=False, gdn=False):
    libs = [tmp_path / name for name in ("expert.so", "vocab.so")]
    for lib in libs:
        lib.touch()
    args = options("--ri-int8", *map(str, libs), "--ri-device-routes", "--ri-int8-prompt", "--check-fast")
    args.max_num_batched_tokens = 16
    args.interleave_ids = list(range(16))
    args.mtp, args.ri_prompt = draft, gdn
    return args


@pytest.mark.parametrize("draft", [False, True])
def test_reject_unchecked_and_conflicting_installation(lab, tmp_path, draft):
    args = _args(tmp_path, draft=draft)
    cfg = fast.configuration(args)
    name = "ri_int8_mtp_prompt_routes" if draft else "ri_int8_prompt_routes"
    assert cfg == {name: tuple(args.ri_int8)} and fast.configuration(options()) is None
    for key, value in dict(
        check_fast=False,
        ri_device_routes=False,
        ri_int8=None,
        real=False,
        init_only=True,
        tp_size=4,
        prompt_ids=[1, 2],
        interleave_ids=[0],
        max_num_batched_tokens=17,
        check_pair_int8=True,
        check_native_pair_int8=args.ri_int8,
        check_draft_int8=True,
        ri_gdn=True,
        ri_qsa=True,
        trace=True,
        pd_role="consumer",
        ri_projection=True,
        ri_fused_bridge=args.ri_int8[0],
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{key: value})))
    if draft:
        with pytest.raises(ValueError):
            fast.configuration(_args(tmp_path, draft=True, gdn=True))
    worker = fast.FastWorker()
    with pytest.raises(ValueError):
        worker.install_fast_910a(cfg, False)
    alias = tmp_path / "alias.so"
    alias.hardlink_to(Path(args.ri_int8[0]))
    for bad in (None, [], ["missing.so"] * 2, [args.ri_int8[0], str(alias)], [*args.ri_int8, None]):
        with pytest.raises(ValueError):
            worker.install_fast_910a({name: bad}, True)
    for extra in (dict(ri_int8=True), dict(ri_prompt=False), dict(ri_bridge=True), dict(ri_gdn=True)):
        with pytest.raises(ValueError):
            worker.install_fast_910a(dict(cfg, **extra), True)


def _setup_worker(monkeypatch, args):
    runner, layers, processor, head, _, _ = live._install(monkeypatch)
    branches = [(layers, processor)]
    if args.mtp:
        draft = live._draft(runner)
        branches.append(([draft.model.layers[0].mlp], draft.logits_processor))
    monkeypatch.setattr(sys.modules["int8_experts_910a"], "Int8Experts", lambda *_: Experts())
    monkeypatch.setitem(sys.modules, "ri_int8_910a", ri)
    worker = fast.FastWorker()
    worker.model_runner, worker.rank = runner, 0
    cfg = fast.configuration(args)
    assert worker.install_fast_910a(cfg, True) == 0
    return worker, cfg, branches, head


@pytest.mark.parametrize("draft", [False, True])
def test_live_40_layers_and_independent_draft_over_mixed_prompts(lab, tmp_path, monkeypatch, draft):
    worker, cfg, branches, head = _setup_worker(monkeypatch, _args(tmp_path, draft=draft))
    name = next(iter(cfg))
    op = worker._fast_ops[name]
    target = op.target if draft else op
    if draft:
        assert target.graphs[0].routes is not op.draft.graphs[0].routes
    prior = None
    try:
        for j, length in enumerate((3, 16, 5, 5, 3)):
            for index, (layers, proc) in enumerate(branches):
                decode = ((2, 1), (2, 2, 1))[index] if draft else (1, 1)
                for n in (length, *decode):
                    for i, layer in enumerate(layers):
                        x, weights, ids = live._case(n, 100 * j + i)
                        out = layer.quant_method.apply(layer, x, weights, ids).routed_out
                        assert ri._bitwise_equal(out, live._expected(x, ids, weights))
                        assert lab.votes[-1][0] == (40 if index else i)
                    proc.projection_hook(head, x[:1, :32], None)
            _, report = worker.fast_stats_910a()
            stats = report[name]
            assert len(lab.grids) == 40 + int(draft)
            assert stats["graphs"] == stats["first_checks"] == 40 * (2 + int(draft))
            assert stats["route_graphs"] == 2 + int(draft)
            assert stats["prompt_changes"] == (0, 1, 2, 2, 3)[j]
            assert stats["prompt_tail_checks"] == 40 * (j + 1 - int(j >= 1))
            if draft:
                assert stats["draft_prompt_graphs"] == 1 and stats["draft_graphs"] == 3
                assert stats["draft_calls"] > stats["calls"] // 40
                assert stats["draft_expert_shapes"]["2"] == 2 * (j + 1)
            replies = [(i, deepcopy(report)) for i in range(8)]
            previous = prior
            prior = fast.validate_reports(replies, 8, cfg, True, prior, prompt_rows=length)
        assert stats["expert_shapes"]["3"] == 80 and stats["prompt_replays"] == 200
        assert stats["rows"] == 40 * (32 + (15 if draft else 10))
        assert len(set(lab.grids)) == len(lab.grids)
        for field in stats:
            broken = deepcopy(replies)
            for _, report in broken:
                del report[name][field]
            with pytest.raises(RuntimeError):
                fast.validate_reports(broken, 8, cfg, True, previous, prompt_rows=3)
        for field in (
            "prompt_changes",
            "prompt_replays",
            "prompt_tail_checks",
            "prompt_graphs",
            "route_graphs",
            "rows",
            "last_prompt",
        ):
            broken = deepcopy(replies)
            for _, report in broken:
                report[name][("draft_" if draft else "") + field] += 1
            with pytest.raises(RuntimeError):
                fast.validate_reports(broken, 8, cfg, True, previous, prompt_rows=3)
        for length in (None, 2, 4, 16):
            with pytest.raises(RuntimeError):
                fast.validate_reports(replies, 8, cfg, True, previous, prompt_rows=length)
        with pytest.raises(RuntimeError):
            fast.validate_reports(replies, 8, cfg, False, previous, prompt_rows=3)
        with pytest.raises(RuntimeError):
            fast.validate_reports(replies, 8, cfg, True, prior, prompt_rows=3)
        if not draft:
            # Every GDN site must observe the same prompts as the 40 experts.
            shared = fast.configuration(_args(tmp_path, gdn=True))
            assert shared == {**cfg, "ri_prompt": True}

            def pair(data, total, shapes):
                return {
                    i: dict(
                        **report,
                        ri_prompt=dict(
                            shapes=shapes,
                            calls=30 * total,
                            verify_calls=30 * total,
                            sites=30,
                            graphs=1,
                            padded_rows=16 * 30 * total,
                            rows=sum(int(k) * v for k, v in shapes.items()),
                        ),
                    )
                    for i, report in data.items()
                }

            previous = pair(previous, 4, {"3": 30, "16": 30, "5": 60})
            for shapes in ({"3": 60, "5": 60, "16": 30}, {"3": 30, "5": 90, "16": 30}):
                data = list(pair(prior, 5, shapes).items())
                if shapes["3"] == 60:
                    fast.validate_reports(data, 8, shared, True, previous, prompt_rows=3)
                else:
                    with pytest.raises(RuntimeError):
                        fast.validate_reports(data, 8, shared, True, previous, prompt_rows=3)
        target.graphs[-1].shapes[3] += 1
        with pytest.raises(RuntimeError, match="per-layer"):
            worker.fast_stats_910a()
    finally:
        assert worker.release_fast_910a() == 0
    assert all(p.projection_hook is None for _, p in branches)
    assert all("apply" not in vars(layer.quant_method) for layers, _ in branches for layer in layers)
    assert target.closed and target.graphs[0].routes.closed and not lab.acl.models


def test_failed_reader_votes_then_is_not_reportable(lab, monkeypatch, tmp_path):
    worker, _, branches, _ = _setup_worker(monkeypatch, _args(tmp_path, draft=True))
    try:
        layer = branches[1][0][0]
        with pytest.raises(ValueError, match="1..16"):
            layer.quant_method.apply(layer, *live._case(17))
        assert lab.votes == [None] and not lab.grids
        with pytest.raises(RuntimeError):
            worker.fast_stats_910a()
    finally:
        worker.release_fast_910a()


def test_one_ar_worker_reuses_both_prompt_plans_and_keeps_live_pages(lab, monkeypatch, tmp_path):
    from helpers import load_overlay
    from test_ri_prompt import record
    from tools import probe_ri_pages_910a as pages, ri_prompt_910a as gdn_ri

    gdn = load_overlay("attention/gdn_910a.py")
    runner, layers, processor, head, _, _ = live._install(monkeypatch)
    cases = {}
    for i, block in enumerate(runner.get_model().model.layers):
        if i % 4 != 3:
            dtype = torch.float32 if i % 3 == 0 else torch.float16
            cases[i] = pages._case(8, False, bool(i % 2), dtype, "cpu", seed=71 + i)
            block.linear_attn = cases[i][1]
    monkeypatch.setitem(sys.modules, "vllm_ascend.attention", NS(gdn_910a=gdn))
    monkeypatch.setitem(sys.modules, "ri_prompt_910a", gdn_ri)
    monkeypatch.setitem(sys.modules, "ri_int8_910a", ri)
    monkeypatch.setattr(sys.modules["int8_experts_910a"], "Int8Experts", lambda *_: Experts())
    worker = fast.FastWorker()
    worker.model_runner, worker.rank = runner, 0
    cfg = fast.configuration(_args(tmp_path, gdn=True))
    assert worker.install_fast_910a(cfg, True) == 0
    owner = worker._fast_ops["ri_prompt"]
    owner.record = record
    previous = None
    try:
        for length, slot in ((3, 5), (16, 3), (5, 5)):
            for n in (length, 1):
                for i, layer in enumerate(layers):
                    x, w, ids = live._case(n, i + n)
                    if i in cases:
                        raw, attn, expected, ref, inputs = cases[i]
                        args = inputs(n)
                        actual = pages.forward(gdn, attn, args, (slot,), 1, fresh=n > 1)
                        control = pages.forward(gdn, ref, args, (slot,), 1, fresh=n > 1)
                        assert ri._bitwise_equal(actual, control) and torch.equal(raw, expected)
                        # Exercise the two real hook owners, not intervening projections.
                        x[:, :512].copy_(actual.reshape(n, 512))
                    routed = layer.quant_method.apply(layer, x, w, ids).routed_out
                    assert ri._bitwise_equal(routed, live._expected(x, ids, w))
                processor.projection_hook(head, routed[:1, :32], None)
            _, report = worker.fast_stats_910a()
            previous = fast.validate_reports(
                [(i, deepcopy(report)) for i in range(8)], 8, cfg, True, previous, prompt_rows=length
            )
        stats = previous[0]["ri_int8_prompt_routes"]
        assert stats["prompt_graphs"] == 40 and stats["prompt_replays"] == 120
        assert owner.stats()["calls"] == 90 and owner.stats()["graphs"] == 1
    finally:
        worker.release_fast_910a()
    assert owner.closed and all(not hasattr(data[1], "_ri_prompt_910a") for data in cases.values())


def test_synthetic_cli_loads_no_snapshot(lab, monkeypatch, tmp_path, capsys):
    lib = tmp_path / "expert.so"
    lib.touch()
    checks = []
    monkeypatch.setattr(probe.check_environment, "check", lambda *, device: checks.append(device))
    monkeypatch.setattr(torch.npu, "device_count", lambda: 1, raising=False)
    monkeypatch.setattr(torch.npu, "set_device", lambda i: checks.append(i), raising=False)
    monkeypatch.setattr(probe.probe_int8_moe, "load_shard", lambda *_: pytest.fail("unexpected snapshot access"))
    monkeypatch.setattr(probe.probe_fused_moe_910a, "synthetic_shard", lambda tp, gen: (tp, gen.initial_seed()))

    def make(tp, seed, path, device):
        assert (tp, seed, path, device) == (8, 918, lib, "npu:0")
        return Experts()

    monkeypatch.setattr(probe.probe_int8_moe, "Int8Experts", make)
    base = ["probe", "--int8-moe", str(lib)]
    for extra in ([], ["--model", str(tmp_path)], ["--model", str(tmp_path), "--synthetic"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            probe.main()
    assert not checks
    monkeypatch.setattr(sys, "argv", base + ["--synthetic"])
    probe.main()
    assert checks == [True, 0]
    token, data = capsys.readouterr().out.split(maxsplit=1)
    assert token == "RI_INT8_PROMPT_OK" and json.loads(data)["synthetic"] is True


_RUNTIME = r"""
#define RT_DEV_BINARY_MAGIC_ELF 1
typedef struct { unsigned magic; const void *data; size_t length; } rtDevBinary_t;
typedef struct { void *args; unsigned argsSize; } rtArgsEx_t;
typedef void *rtStream_t;
static int rtDevBinaryRegister(rtDevBinary_t *b, void **h) { *h = (void *)b->data; return !b->length; }
static int rtFunctionRegister(void *h, const char *a, const char *b, void *d, int n) {
    return !h || a != b || d || n;
}
static rtArgsEx_t *saved[4];
static unsigned next;
static int rtKernelLaunchWithFlagV2(const char *stub, uint32_t blocks, rtArgsEx_t *info,
                                    void *a, void *stream, int b, void *c) {
    const unsigned grids[] = {16, GATE_BLOCKS, 128, 128}, args[] = {4, 7, 4, 8};
    if (!stub || !info || next >= 4 || a || b || c || (uintptr_t)stream != 80) return 11;
    if (blocks != grids[next] || info->argsSize != args[next] * sizeof(void *)) return 12;
    saved[next++] = info;
    return 0;
}
void *operand(unsigned i, unsigned k) { return ((void **)saved[i]->args)[k]; }
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("cc"), reason="Linux host C compiler")
@pytest.mark.parametrize("tp,width,blocks", [(8, 64, 128), (4, 128, 256)])
def test_real_c_launcher_retains_each_extent_without_rebuilding(lab, tmp_path, tp, width, blocks, request):
    source = Path(__file__).resolve().parents[2] / "native/int8_moe/launch.c"
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/kernel.h").write_text("")
    (tmp_path / "rt_external_kernel.h").write_text(_RUNTIME)
    for name in ("int8_prep", "int8_moe_gate_up", "int8_moe_down"):
        (tmp_path / f"{name}.o").write_bytes(b"stub")
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Werror",
            "-Wno-unused-function",
            "-fPIC",
            "-shared",
            f"-DGATE_BLOCKS={blocks}",
            "-I.",
            str(source),
            "-o",
            "host.so",
        ],
        cwd=tmp_path,
        check=True,
    )
    from tools import probe_graph_910a as graph

    lib = ct.CDLL(str(tmp_path / "host.so"))
    graph._setup_experts_lib(lib)
    assert lib.moe_init() == 0
    lib.operand.restype = ct.c_void_p
    commands = ct.create_string_buffer(lib.moe_record_bytes())
    reader = prompt.FixedPromptExpert(Experts(width), True, routes=lab.bank, site=0, vote=lab.vote, tp=tp)
    request.addfinalizer(reader.close)
    reader(*live._case(3))
    grid = reader.graphs[16]
    table = graph._record_experts(lib, commands, grid.n, width, grid.tensors, 80)
    indices = ((0, 7, 8, 13), (7, 8, 1, 3, 4, 9, 14), (9, 10, 11, 15), (10, 11, 1, 2, 5, 6, 12, 16))
    for i, layout in enumerate(indices):
        assert [lib.operand(i, k) for k in range(len(layout))] == [table[j] for j in layout]
    # The original pointer array may change; retained C descriptors may not.
    table[13] = None
    for n in (3, 16, 4, 15, 3):
        reader(*live._case(n))
        assert grid.params[1].tolist() == [n, 8, width, 2048, width // 16, 4]
        assert grid.params[2].tolist() == [n * 8, width]
        assert [
            ct.c_int32.from_address(lib.operand(i, len(layout) - 1)).value for i, layout in enumerate(indices)
        ] == [n, n, 8 * n, n]
