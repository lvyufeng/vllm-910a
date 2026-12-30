# SPDX-License-Identifier: Apache-2.0
"""Actual C masked launcher with a CPU test runtime, not a device kernel."""

import ctypes as ct
import shutil
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_live_ri import config
from test_tbe_fa import _write_build_dir
from tools import fast_worker_910a as fast
from tools import probe_ri_qsa_910a as probe
from tools import ri_tbe_fa_910a as ri


KEY = "ri_tbe_fa"
_RUNTIME = r"""
#define RT_DEV_BINARY_MAGIC_ELF 1
typedef struct { unsigned magic, version; void *data; uint64_t length; } rtDevBinary_t;
typedef struct { void *args; unsigned argsSize; unsigned isNoNeedH2DCopy; } rtArgsEx_t;
typedef void *rtStream_t;
static int rtDevBinaryRegister(rtDevBinary_t *b, void **handle) {
    *handle = b->data;
    return b->magic != 1 || b->version || !b->length;
}
static int rtFunctionRegister(void *h, const char *a, const char *b, void *d, int n) {
    return !h || a != b || d || n;
}
static rtArgsEx_t *saved[3];
static int rtKernelLaunchWithFlagV2(const void *stub, uint32_t blocks, rtArgsEx_t *info,
                                  void *a, void *stream, int b, void *c) {
    if (!stub || blocks != 4 || !info || info->argsSize != 6 * sizeof(void *) ||
        info->isNoNeedH2DCopy || a || b || c) return 19;
    if ((uintptr_t)stream == 99) return 27;
    if ((uintptr_t)stream == 80) saved[2] = info;
    else if ((uintptr_t)stream != 70) return 31;
    else if (!saved[0] || saved[0] == info) saved[0] = info;
    else saved[1] = info;
    return 0;
}
void *address(unsigned slot) { return saved[slot]; }
void *operand(unsigned slot, unsigned i) { return ((void **)saved[slot]->args)[i]; }
"""


def build(root, heads):
    if not sys.platform.startswith("linux") or not shutil.which("cc"):
        pytest.skip("requires a Linux host C compiler")
    d, key = _write_build_dir(root, heads)
    (d / "runtime").mkdir()
    (d / "runtime/kernel.h").write_text("")
    (d / "acl").mkdir()
    (d / "acl/acl.h").write_text(
        "typedef int aclError; enum { ACL_SUCCESS, ACL_ERROR_REPEAT_INITIALIZE };\nstatic int aclInit(void *p) { return p ? -1 : ACL_ERROR_REPEAT_INITIALIZE; }\n"
    )
    (d / "rt_external_kernel.h").write_text(_RUNTIME)
    source = Path(__file__).resolve().parents[2] / "native/masked_fa/qwen4_fa_lib.c"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-I.",
            str(source),
            "-o",
            ri.fa.LIB_NAME,
        ],
        cwd=d,
        check=True,
    )
    return d, key


def test_host_abi_rejects_invalid_descriptors_and_operands(tmp_path):
    d, key = build(tmp_path, 2)
    launcher = ri.fa._Launcher(d / ri.fa.LIB_NAME)
    assert launcher.init() == launcher.init() == 0
    handle = launcher.register(d / (key + ".o"), key)
    size = launcher.args_bytes()
    assert 0 < size <= 4096
    command = ct.create_string_buffer(size)
    lib = launcher._lib
    assert lib.qwen4_fa_args_init(ct.byref(command, 1), size) == -1
    assert launcher.args_init(command) == 0
    args = [command, size, handle, key.encode(), 4, *range(32, 224, 32), 70]
    launch = lib.qwen4_fa_launch_mask_args
    for idx, value in (
        (0, None),
        (0, ct.byref(command, 1)),
        (1, size + 1),
        (2, 0),
        (3, b"wrong"),
        (4, 0),
        (4, 33),
        (5, 33),
        (6, 32),
        (8, 0),
        (10, 0),
        (11, 0),
    ):
        bad = args.copy()
        bad[idx] = value
        assert launch(*bad) == -1
    assert launch(*args[:-1], 99) == 27
    assert launch(*args) == 0
    launcher.release(handle)
    assert launch(*args) == -1


class Lab:
    def __init__(self, patch, root, heads, *, rank=0):
        self.heads, self.rank = heads, rank
        self.directory, self.key = build(root, heads)
        self.qsa = load_overlay("models/qwen4_exp/qsa_910a.py")
        self.stream = NS(npu_stream=70)
        self.fault = None
        self.events = []
        self.replays = 0
        self.fmt = 2
        self.device = 0
        patch.setenv("TASK_QUEUE_ENABLE", "0")
        patch.setattr(ri.fa, "_device_key", lambda d: ("npu", 0))
        patch.setattr(
            torch,
            "npu",
            NS(
                current_device=lambda: self.device,
                current_stream=lambda d: self.stream,
                is_current_stream_capturing=lambda: False,
            ),
            raising=False,
        )
        patch.setitem(
            sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102), get_npu_format=lambda t: self.fmt)
        )
        patch.setattr(ri, "_record", self.record)
        original = ri.fa._Launcher.launch_args

        def submit(launcher, storage, **kwargs):
            rc = original(launcher, storage, **kwargs)
            assert rc == 0
            self.lib = lib = launcher._lib
            lib.address.restype = lib.operand.restype = ct.c_void_p
            ptrs = tuple(kwargs[key + "_ptr"] for key in ("q", "k", "v", "mask", "o", "l"))
            slot = 2 if kwargs["stream_ptr"] == 80 else int(self.events == ["eager"])
            assert ptrs == self.saved(slot)
            self.events.append(("eager", "warm", "capture")[slot])
            self.emulate(slot)
            return 0

        patch.setattr(ri.fa._Launcher, "launch_args", submit)

    def saved(self, slot):
        assert self.lib.address(slot)
        return tuple(self.lib.operand(slot, i) for i in range(6))

    def emulate(self, slot):
        # Consume only the six actual C addresses, with an independent NZ
        # layout interpretation. The fully masked padding may contain NaNs.
        def tensor(ptr, *shape, dtype=torch.float16):
            size = torch.Size(shape).numel() * dtype.itemsize
            return torch.frombuffer((ct.c_byte * size).from_address(ptr), dtype=dtype).view(*shape)

        h = self.heads
        qp, kp, vp, mp, op, lp = self.saved(slot)
        query = tensor(qp, h, 16, 16, 16).transpose(1, 2).reshape(h, 16, 256)
        key, value = (tensor(p, h, 16, 512, 16).transpose(1, 2).reshape(h, 512, 256) for p in (kp, vp))
        mask = tensor(mp, 32, 16, 16).transpose(0, 1).reshape(16, 512)
        assert ((mask == 1) | (mask == 0)).all()
        live = (~mask.bool()).any(-1).sum().item()
        assert not query[:, live:].count_nonzero() and mask[live:].all()
        scores = (query.float() @ key.float().transpose(1, 2)).masked_fill(mask.bool(), -torch.inf)
        output = scores.softmax(-1) @ value.float()
        lse = torch.logsumexp(scores, -1)
        if self.fault == "common_lse":
            lse += 1
        if self.fault == "common_out":
            output += 1
        tensor(op, h, 16, 16, 16).copy_(output.view(h, 16, 16, 16).transpose(1, 2))
        tensor(lp, h, 16, dtype=torch.float32).copy_(lse)

    @contextmanager
    def record(self, grid, *, before_capture):
        self.grid = grid
        grid.compute()
        before_capture()
        grid.capture_stream = NS(npu_stream=80)
        self.stream.npu_stream = 80
        try:
            grid.compute()
        finally:
            self.stream.npu_stream = 70
        assert len({self.lib.address(i) for i in range(3)}) == 3
        captured = self.saved(2)
        assert self.saved(1) == captured and not set(captured) & set(self.saved(0))

        def replay():
            assert all(torch.isnan(t).all() for t in (*grid.ws.buffers(), grid.out))
            assert self.saved(2) == captured
            if self.fault == "missing":
                return
            grid.ws.pack(grid.q, grid.k, grid.v, grid.blocked, 1 / 16)
            self.emulate(2)
            grid.out.copy_(ri.fa.unpack_output(grid.ws.o_nz, 16))
            self.replays += 1
            if self.fault == "mask":
                grid.ws.mask_nz[0, 0, 0, 0] = 1
            if self.fault == "output":
                grid.out[0, 0, 0] += 1
            if self.fault == "lse":
                grid.ws.l[0, 0, 0] += 1

        try:
            yield replay
        finally:
            assert grid.kernel._handle and self.saved(2) == captured
            self.events.append("destroy")


@pytest.mark.parametrize("heads", [2, 4])
def test_single_grid_records_once_and_reuses_all_live_shapes(tmp_path, monkeypatch, heads):
    lab = Lab(monkeypatch, tmp_path, heads)
    api = ri.fa.MaskedFA(lab.directory, heads, torch.device("cpu"))
    stats = probe.verify(lab.qsa, heads, "cpu", kernel=api, ri_tbe=True)
    assert stats["graphs"] == 1 and stats["shapes"] == 4 and stats["rows"] == 37
    assert stats["lse_checks"] == stats["replays"] == lab.replays == 12
    assert lab.events == ["eager", "warm", "capture"] + ["eager"] * 11 + ["destroy"]
    assert lab.qsa._dense_attention is None
    api.close()
    api.close()
    with pytest.raises(RuntimeError, match="Closed"):
        api(None, None, None, None, 1 / 16)


class Impl:
    scale = 1 / 16

    def forward(
        self,
        layer,
        query,
        kv_cache,
        md,
        output,
        *,
        token_to_req,
        logical_positions,
        seq_lens,
        current_kv=None,
        dcp_topk=None,
    ):
        key, value = kv_cache[:2]
        if key.shape[2] == 128:
            key, value = key.transpose(1, 2), value.transpose(1, 2)
        return layer.qsa.attend(
            query,
            key,
            value,
            md,
            layer.topk_indices_buffer,
            token_to_req,
            logical_positions,
            seq_lens,
            self.scale,
            output,
            dense_width=layer.indexer.token_topk,
            fixed_qk=layer._910a_fixed_qk,
        )


class Worker(Lab):
    def __init__(self, patch, root, size=8, draft=False, rank=0, group=None):
        super().__init__(patch, root, 16 // size, rank=rank)
        self.size, self.draft = size, draft
        self.tags = []
        if group is None:
            group = object()

            def gather(items, tag, **kwargs):
                assert kwargs["group"] is group
                self.tags.append(tag)
                items[:] = [tag] * size
                if self.fault == "peer":
                    items[-1] = None

            patch.setattr(torch.distributed, "all_gather_object", gather)
        tp = NS(world_size=size, rank_in_group=rank, cpu_group=group)
        patch.setitem(
            sys.modules, "vllm.distributed", NS(get_tp_group=lambda: tp, get_pp_group=lambda: NS(world_size=1))
        )
        patch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp", NS(qsa_910a=self.qsa))
        self.layers = [
            NS(
                impl=Impl(),
                num_heads=self.heads,
                num_kv_heads=self.heads // 2,
                head_dim=256,
                indexer=NS(skip_topk=False, token_topk=2048),
                q_norm=NS(weight=torch.ones(256)),
                qsa=self.qsa,
                topk_indices_buffer=None,
                _910a_fixed_qk=size == 8 and i < 10,
            )
            for i in range(10 + draft)
        ]
        blocks = [NS(self_attn=self.layers[i // 4]) if i % 4 == 3 else NS() for i in range(40)]
        spec = (
            NS(num_speculative_steps=1, model=NS(model=NS(layers=[NS(self_attn=self.layers[-1])])))
            if draft
            else None
        )
        self.worker = fast.FastWorker()
        self.worker.model_runner = NS(get_model=lambda: NS(model=NS(layers=blocks)), speculator=spec)
        self.worker.rank = rank
        self.args = config("--ri-tbe-fa", str(self.directory), "--check-fast")
        vars(self.args).update(
            tp_size=size,
            mtp=draft,
            prompt_ids=[1, 2, 3],
            max_tokens=3,
            max_num_batched_tokens=16,
            interleave_ids=None,
        )
        self.options = fast.configuration(self.args)
        self.metrics = (
            dict(draft_tokens=1, verified_tokens=1, accepted_tokens=1, rejected_tokens=0) if draft else None
        )

    def start(self):
        assert self.worker.install_fast_910a(self.options, True) == self.rank
        self.sites = self.worker._fast_ops[KEY]

    def call(self, site, n, context, *, seed=7):
        layer = self.layers[site]
        gen = torch.Generator().manual_seed(seed + site + 101 * self.rank)
        # Only live rows are initialized, even when a head-major page needs
        # transposition to match the public attend() boundary.
        shape = (self.heads // 2, 128) if site % 2 else (128, self.heads // 2)
        slab = torch.full((4, 3, *shape, 256), float("nan"), dtype=torch.float16)
        keys, values = slab[:, 0], slab[:, 2]
        pages = torch.randperm(3, generator=gen) + 1
        ids = torch.arange(context)
        for cache in (keys, values):
            self.qsa.store(
                cache.transpose(1, 2) if site % 2 else cache,
                pages[ids // 128] * 128 + ids % 128,
                torch.randn(context, self.heads // 2, 256, generator=gen).half(),
            )
        before = slab.view(torch.int16).clone()
        md = NS(block_table=pages[None], num_actual_tokens=n)
        query = torch.randn(n + 1, self.heads, 256, generator=gen).half()
        self.out = torch.full_like(query, -87)
        returned = layer.impl.forward(
            layer,
            query,
            (keys, values),
            md,
            self.out,
            token_to_req=torch.zeros(n, dtype=torch.long),
            logical_positions=torch.arange(context - n, context),
            seq_lens=torch.tensor([context]),
            current_kv=None,
            dcp_topk=None,
        )
        assert returned is self.out and not returned[n:].count_nonzero()
        assert torch.isfinite(returned).all() and torch.equal(slab.view(torch.int16), before)

    def run(self, prompt=3):
        for step, n in enumerate([prompt, 2, 1] if self.draft else [prompt, 1, 1]):
            context = prompt + (step + 1 if step and self.draft else step)
            for site in range(len(self.layers)):
                self.call(site, n, context, seed=step * 17)
        return self.worker.fast_stats_910a()

    def validate(self, replies, previous=None, prompt=3):
        return fast.validate_reports(
            replies,
            self.size,
            self.options,
            True,
            previous,
            prompt_rows=prompt,
            output_rows=3,
            metrics=self.metrics,
        )

    def close(self):
        self.worker.release_fast_910a()
        self.worker.release_fast_910a()
        assert self.qsa._dense_attention is None and all("forward" not in vars(layer.impl) for layer in self.layers)
        assert self.sites.op.closed and self.sites.op.kernel.closed
        assert self.sites.op.kernel.grid.kernel._handle is None


@pytest.mark.parametrize("size,draft", [(4, False), (8, False), (8, True)])
def test_worker_uses_one_grid_for_all_sites_and_reconstructs_coverage(monkeypatch, tmp_path, size, draft):
    with torch.inference_mode():
        lab = Worker(monkeypatch, tmp_path, size, draft)
        lab.start()
        prior = None
        for request, prompt in enumerate((3, 16, 3), 1):
            _, stats = lab.run(prompt)
            replies = [(i, deepcopy(stats)) for i in range(size)]
            current = lab.validate(replies, prior, prompt)
            row = current[0][KEY]
            assert row["calls"] == row["replays"] == row["lse_checks"] == lab.replays == request * 3 * (10 + draft)
            assert row["graphs"] == 1 and row["draft_calls"] == request * 3 * draft
            assert row["shapes"] == (1 + int(request > 1) + 1 + draft) * (1 + draft)
            assert len(lab.tags) == 1 + 2 * row["calls"] and lab.events.count("capture") == 1
            for field in (
                "verify_calls",
                "graphs",
                "fallbacks",
                "shapes",
                "lse_checks",
                "sites",
                "draft_rows",
                "heads",
                "rows",
                "max_lse_abs",
                "request",
                "max_context",
            ):
                broken = deepcopy(replies)
                for _, r in broken:
                    r[KEY][field] += 1
                with pytest.raises(RuntimeError):
                    lab.validate(broken, prior, prompt)
            for field in ("kernel_sha256", "steps", "layouts", "max_abs"):
                broken = deepcopy(replies)
                broken[1][1][KEY][field] = {
                    "steps": [],
                    "layouts": [],
                    "kernel_sha256": "a" * 64,
                    "max_abs": float("nan"),
                }[field]
                with pytest.raises(RuntimeError):
                    lab.validate(broken, prior, prompt)
            prior = current
        lab.close()
        assert lab.events[-1] == "destroy"


@pytest.mark.parametrize(
    "fault",
    [
        "mask",
        "lse",
        "common_lse",
        "common_out",
        "missing",
        "output",
        "peer",
        "stream",
        "format",
        "packing",
        "descriptor",
        "sparse",
        "recursive",
        "device",
        "tree",
        "wrong_site",
        "nested",
    ],
)
def test_bad_replay_stops_before_publication_and_releases(monkeypatch, tmp_path, fault):
    lab = Worker(monkeypatch, tmp_path)
    lab.start()
    lab.call(0, 3, 3)
    lab.fault = fault
    if fault == "format":
        lab.fmt = 29
    if fault == "recursive":
        lab.sites.op.kernel.lock.acquire()
    if fault == "device":
        lab.device = 1
    if fault == "tree":
        lab.layers[1]._910a_fixed_qk = False
    if fault == "stream":
        lab.stream.npu_stream = 113
    if fault == "packing":
        lab.grid.ws.k_nz = lab.grid.ws.v_nz
    if fault == "descriptor":
        lab.grid.capture = lab.grid.warm
    if fault == "sparse":
        lab.layers[1].indexer.skip_topk = True
    if fault == "nested":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    count = len(lab.tags)
    with pytest.raises((RuntimeError, AssertionError)):
        lab.call(2 if fault == "wrong_site" else 1, 3, 3)
    assert len(lab.tags) == count + 1 and (lab.out == -87).all() and lab.sites.failed
    with pytest.raises(RuntimeError, match="incomplete"):
        lab.worker.fast_stats_910a()
    lab.close()


def test_exclusive_cli_and_install_fail_closed(monkeypatch, tmp_path):
    lab = Worker(monkeypatch, tmp_path, 8, True)
    for key, value in (
        ("check_fast", False),
        ("tp_size", 4),
        ("ri_qsa", True),
        ("ri_projection", True),
        ("ri_gdn", True),
        ("tbe_fa", str(tmp_path)),
        ("max_tokens", 17),
        ("interleave_ids", [1]),
        ("pd_role", "consumer"),
    ):
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(lab.args), **{key: value})))
    for other, verify in (({}, False), ({"ri_qsa": True}, True), ({"tbe_fa": str(tmp_path)}, True)):
        with pytest.raises(ValueError):
            lab.worker.install_fast_910a({**lab.options, **other}, verify)
    lab.fault = "peer"
    with pytest.raises(RuntimeError, match="peer rejected installation"):
        lab.start()
    assert lab.qsa._dense_attention is None and all("forward" not in vars(layer.impl) for layer in lab.layers)
    lab.layers[0].indexer.skip_topk = True
    with pytest.raises(RuntimeError, match="unsupported QSA"):
        lab.start()
    assert lab.tags[-1] is None and not lab.events


def test_rejection_trimming_and_physical_run_ahead(monkeypatch, tmp_path):
    lab = Worker(monkeypatch, tmp_path, draft=True)
    lab.start()
    # Rejected speculative row 5 is overwritten at step 2. The last pair
    # is accepted but only its first token is visible. No draft on run-ahead.
    for step, (rows, length) in enumerate(((3, 3), (2, 5), (2, 6), (1, 7))):
        for site in range(11 if step < 3 else 10):
            lab.call(site, rows, length, seed=step)
    _, report = lab.worker.fast_stats_910a()
    replies = [(i, deepcopy(report)) for i in range(8)]
    lab.metrics.update(draft_tokens=2, verified_tokens=2, rejected_tokens=1)
    row = lab.validate(replies)[0][KEY]
    assert row["calls"] == 43 and row["draft_calls"] == 3
    assert row["max_context"] == 7 and row["rows"] == 87
    for index, field, bad in ((4, 2, 8), (5, 1, 1), (6, 2, 6), (3, 3, 1), (1, 0, 0)):
        broken = deepcopy(replies)
        for _, entry in broken:
            entry[KEY]["steps"][index][field] = bad
        with pytest.raises(RuntimeError):
            lab.validate(broken)
    lab.metrics.update(accepted_tokens=2, rejected_tokens=0)
    with pytest.raises(RuntimeError, match="MTP schedule"):
        lab.validate(replies)
    lab.close()


@pytest.mark.parametrize("size,draft", [(4, False), (8, True)])
def test_model_cli_stops_before_loading_device(monkeypatch, tmp_path, size, draft):
    from tools import probe as model_probe

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setitem(sys.modules, "check_environment", NS(check=stop))
    (tmp_path / "config.json").write_text('{"architectures":["Qwen4ExpForCausalLM"]}')
    args = [
        "probe",
        "--real",
        "--model",
        str(tmp_path),
        "--tp-size",
        str(size),
        "--kv-cache-mib",
        "256",
        "--prompt-ids",
        "1",
        "2",
        "3",
        "--max-tokens",
        "4",
        "--ri-tbe-fa",
        str(tmp_path),
        "--check-fast",
    ]
    if draft:
        args.append("--mtp")
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(Stop):
        model_probe.main()
    for conflict in (["--ri-qsa"], ["--tbe-fa", str(tmp_path)], ["--time-ri-joined"]):
        monkeypatch.setattr(sys, "argv", args + conflict)
        with pytest.raises(SystemExit) as exc:
            model_probe.main()
        assert exc.value.code == 2
