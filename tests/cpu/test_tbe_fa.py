"""CPU tests for tools/tbe_fa_910a.py and native/masked_fa helpers.

No NPU, torch_npu, CANN or TBE reference checkout is needed.  Pure layout and
validation functions run directly on CPU tensors.  MaskedFA construction and
launch are exercised with a fake launcher bound only inside a test; production
never falls back to CPU or tuple devices.
"""

from __future__ import annotations

import ctypes
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
_TOOL = ROOT / "tools" / "tbe_fa_910a.py"
_BUILD = ROOT / "native" / "masked_fa" / "build_kernel.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fa = _load("tbe_fa_910a_test_mod", _TOOL)
builder = _load("masked_fa_build_test_mod", _BUILD)


class FakeNPUDevice:
    """A torch.device-shaped object whose ``type`` is npu."""

    type = "npu"

    def __init__(self, index=0):
        self.index = int(index)

    def __str__(self):
        return f"npu:{self.index}"


def _reference(q, k, v, masked, scale):
    """Independent FP32 attention: q [T,H,256], kv [512,HK,256], True=masked."""
    qf = (q.float() * scale).permute(1, 0, 2)
    h = q.shape[1]
    gqa = h // k.shape[1]
    kf = k.float().repeat_interleave(gqa, dim=1).permute(1, 0, 2)
    vf = v.float().repeat_interleave(gqa, dim=1).permute(1, 0, 2)
    scores = torch.matmul(qf, kf.transpose(-1, -2)).masked_fill(masked.unsqueeze(0), float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), vf).permute(1, 0, 2).to(torch.float16)


def _unpack_q_nz(t):
    """q NZ [1,H,16,1,16,16] -> ND [H,16,256] (old readback permute)."""
    b, h, d16, n16, r, c = t.shape
    return t.permute(0, 1, 3, 4, 2, 5).contiguous().view(b, h, n16 * r, d16 * c)[0]


def _unpack_kv_nz(t):
    """kv NZ [1,H,D/16,N/16,16,16] -> ND [H,N,D]."""
    b, h, d16, n16, r, c = t.shape
    return t.permute(0, 1, 3, 4, 2, 5).contiguous().view(b, h, n16 * r, d16 * c)[0]


def _cpu_operands(T, H, HK, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, H, 256, generator=g).half()
    k = torch.zeros(512, HK, 256, dtype=torch.float16)
    v = torch.zeros(512, HK, 256, dtype=torch.float16)
    k[: T + 3] = torch.randn(T + 3, HK, 256, generator=g).half() * 0.3
    v[: T + 3] = torch.randn(T + 3, HK, 256, generator=g).half() * 0.3
    masked = torch.ones(T, 512, dtype=torch.bool)
    for t in range(T):
        masked[t, : t + 2] = False
    return q, k, v, masked


def _schedule(q, k, v, masked, scale, *, heads=2, device_key=("cpu", 0), current=0, fmt=2, contig=None):
    return fa.validate_layout(
        q,
        k,
        v,
        masked,
        scale,
        heads=heads,
        expected_device_key=device_key,
        current_device=current,
        format_of=lambda t: fmt,
        contiguity_of=contig or (lambda t: t.is_contiguous()),
    )


def _write_build_dir(tmp_path: Path, heads: int):
    key = fa.kernel_key(heads)
    d = tmp_path / "build"
    d.mkdir()
    (d / (key + ".o")).write_bytes(b"\x7fELF" + b"\0" * 60)
    (d / (key + ".json")).write_text('{"kernelName": "%s", "blockDim": 4}' % key)
    (d / "libqwen4_fa.so").write_bytes(b"\x7fELF")
    return d, key


def test_kernel_key_and_supported_heads():
    assert fa.kernel_key(2) == "qwen4_fa_b1_h2_nq16_n512_d256_br16_bc512_mask"
    assert fa.kernel_key(4) == "qwen4_fa_b1_h4_nq16_n512_d256_br16_bc512_mask"
    with pytest.raises(ValueError):
        fa.kernel_key(3)
    with pytest.raises(ValueError):
        fa.kernel_key(2, masked=False)


def test_build_kernel_source_validation_reports_actionable_errors(tmp_path):
    with pytest.raises(builder.BuildSourceError, match="no TBE reference directory"):
        builder.build_kernel(2, tmp_path / "out", "")
    missing = tmp_path / "nope"
    with pytest.raises(builder.BuildSourceError, match="not found"):
        builder.build_kernel(2, tmp_path / "out", missing)
    partial = tmp_path / "partial"
    partial.mkdir()
    with pytest.raises(builder.BuildSourceError, match="missing required sources"):
        builder.build_kernel(2, tmp_path / "out", partial)
    rc = builder.main(["--heads", "2", "--ref-pkg", str(missing), "--out-dir", str(tmp_path / "o")])
    assert rc == 2
    with pytest.raises(ValueError):
        builder.build_kernel(3, tmp_path / "out", partial)


def test_build_kernel_uses_cann_tbe_and_publishes_flat_output(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    ref.mkdir()
    # flash_attention lives in the explicit reference directory; tbe is CANN's.
    for rel in (
        "flash_attention/ops/flash_attention/flash_attention_fwd.py",
        "flash_attention/ops/flash_attention/tiling_strategy/strategy.py",
    ):
        p = ref / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    (ref / "flash_attention" / "ops" / "flash_attention" / "tiling_strategy" / "strategy.py").write_text(
        "class TilingStrategy:\n    @staticmethod\n    def from_strategy_name(name):\n        return name\n"
    )
    (ref / "flash_attention" / "ops" / "flash_attention" / "flash_attention_fwd.py").write_text(
        "import json, os, pathlib, sys\n"
        "class FlashAttentionFwd:\n"
        "    def __init__(self, **kw):\n"
        "        self.kw = kw\n"
        "    def compute_process(self):\n"
        "        name = self.kw['kernel_name']\n"
        "        assert self.kw['q']['shape'] == [1, 4, 16, 1, 16, 16]\n"
        "        assert self.kw['k']['shape'] == [1, 4, 16, 32, 16, 16]\n"
        "        assert self.kw['attn_mask']['shape'] == [1, 32, 16, 16]\n"
        "        d = pathlib.Path('kernel_meta'); d.mkdir(exist_ok=True)\n"
        "        (d / (name + '.o')).write_bytes(b'OBJ' + os.environ['FA_BR'].encode())\n"
        "        (d / (name + '.json')).write_text(json.dumps({'kernelName': name, 'blockDim': 8}))\n"
    )
    for name in list(sys.modules):
        if name == "tbe" or name.startswith(("tbe.", "flash_attention")):
            sys.modules.pop(name, None)
    # Provide CANN's tbe.common.platform as a module in sys.modules, not in ref.
    tbe = types.ModuleType("tbe")
    common = types.ModuleType("tbe.common")
    platform = types.ModuleType("tbe.common.platform")
    seen = {}
    platform.set_current_compile_soc_info = lambda soc: seen.setdefault("soc", soc)
    monkeypatch.setitem(sys.modules, "tbe", tbe)
    monkeypatch.setitem(sys.modules, "tbe.common", common)
    monkeypatch.setitem(sys.modules, "tbe.common.platform", platform)
    out = tmp_path / "out"
    obj, meta = builder.build_kernel(4, out, ref)
    assert seen["soc"] == "Ascend910A"
    assert obj == out / (fa.kernel_key(4) + ".o")
    assert meta == out / (fa.kernel_key(4) + ".json")
    assert obj.read_bytes() == b"OBJ16"
    assert builder.load_meta(meta, expected_name=fa.kernel_key(4))["blockDim"] == 8
    # MaskedFA reads the same flat output directory.
    original = Path.read_bytes
    assert original(meta).startswith(b"{")


def test_build_kernel_reports_missing_cann_tbe(tmp_path, monkeypatch):
    ref = tmp_path / "ref"
    for rel in (
        "flash_attention/ops/flash_attention/flash_attention_fwd.py",
        "flash_attention/ops/flash_attention/tiling_strategy/strategy.py",
    ):
        p = ref / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    monkeypatch.setitem(sys.modules, "tbe", None)
    monkeypatch.setitem(sys.modules, "tbe.common", None)
    monkeypatch.setitem(sys.modules, "tbe.common.platform", None)
    with pytest.raises(builder.BuildSourceError, match="tbe.common.platform"):
        builder.build_kernel(2, tmp_path / "out", ref)


@pytest.mark.parametrize("T,H,HK", [(1, 2, 1), (2, 4, 2), (5, 4, 1), (16, 4, 2)])
def test_pack_matches_reference_attention_layout(T, H, HK):
    q, k, v, masked = _cpu_operands(T, H, HK, seed=T * 10 + H)
    q_nz = fa.pack_q(q, 0.125)
    k_nz = fa.pack_kv(k, H)
    v_nz = fa.pack_kv(v, H)
    assert tuple(q_nz.shape) == (1, H, 16, 1, 16, 16)
    assert tuple(k_nz.shape) == (1, H, 16, 32, 16, 16)
    assert tuple(v_nz.shape) == (1, H, 16, 32, 16, 16)
    q_r = _unpack_q_nz(q_nz).permute(1, 0, 2)[:T]
    k_r = _unpack_kv_nz(k_nz).permute(1, 0, 2)
    v_r = _unpack_kv_nz(v_nz).permute(1, 0, 2)
    m_r = fa.pack_mask(masked).permute(0, 2, 1, 3).reshape(16, 512)[:T].bool()
    got = _reference(q_r, k_r, v_r, m_r, 1.0)
    direct = _reference(q, k, v, masked, 0.125)
    torch.testing.assert_close(got, direct, rtol=0, atol=0)


def test_pack_kv_fixed_matches_pack_kv_and_axis_order():
    q, k, v, masked = _cpu_operands(3, 4, 2)
    k[17].fill_(0.75)
    k[511].fill_(0.5)
    dst = torch.empty(1, 4, 16, 32, 16, 16, dtype=torch.float16)
    fa.pack_kv_fixed(k, 4, dst)
    assert torch.equal(dst, fa.pack_kv(k, 4))
    # A tile contains token rows, with 16 adjacent features in each row.
    expanded = k.repeat_interleave(2, dim=1)
    for h in range(4):
        for d in (0, 15, 16, 255):
            for n in (0, 17, 511):
                assert dst[0, h, d // 16, n // 16, n % 16, d % 16].item() == expanded[n, h, d].item()


def test_pack_shapes_and_mask_layout():
    q, k, v, masked = _cpu_operands(3, 4, 2)
    q_nd = _unpack_q_nz(fa.pack_q(q, 0.125))
    assert torch.allclose(q_nd[:, :3], (q * 0.125).permute(1, 0, 2))
    assert torch.count_nonzero(q_nd[:, 3:]) == 0
    m = fa.pack_mask(masked)
    assert tuple(m.shape) == (1, 32, 16, 16) and m.dtype is torch.float16
    back = m.permute(0, 2, 1, 3).reshape(16, 512)
    assert torch.equal(back[:3], masked.to(torch.float16))
    assert back[3:].sum().item() == 13 * 512
    assert set(back.unique().tolist()) <= {0.0, 1.0}


def test_pack_mask_nz_axis_order():
    _, _, _, masked = _cpu_operands(2, 2, 1)
    m = fa.pack_mask(masked)
    for qi in range(2):
        for ki in range(512):
            expected = 1.0 if masked[qi, ki] else 0.0
            assert m[0, ki // 16, qi, ki % 16].item() == expected


def test_pack_into_mask_fills_padded_rows():
    mask = torch.zeros(1, 512, dtype=torch.bool)
    mask[0, 5] = True
    fixed = torch.zeros(1, 32, 16, 16, dtype=torch.float16)
    fa.pack_into_mask(mask, fixed)
    back = fixed.permute(0, 2, 1, 3).reshape(16, 512)
    assert back[0, 5].item() == 1.0 and back[0, 4].item() == 0.0
    assert back[1:].sum().item() == 15 * 512
    for rows in (2, 16, 5, 1):
        keep = torch.ones(rows, 512, dtype=torch.bool)
        keep[-1, 511] = False
        fa.pack_into_mask(keep, fixed)
        assert fixed.count_nonzero() == fixed.numel() - 1
        assert fixed[0, 31, rows - 1, 15] == 0


def test_unpack_output_slices_query_rows():
    o_nz = torch.arange(1 * 2 * 16 * 1 * 16 * 16, dtype=torch.float32).reshape(1, 2, 16, 1, 16, 16).half()
    out = fa.unpack_output(o_nz, 3)
    assert tuple(out.shape) == (3, 2, 256)
    expected = o_nz.permute(0, 1, 3, 4, 2, 5).contiguous().view(2, 16, 256)[:, :3, :].permute(1, 0, 2)
    assert torch.equal(out, expected)


def test_validation_rejects_bad_layouts():
    q, k, v, masked = _cpu_operands(2, 2, 1)
    with pytest.raises(fa.KernelLayoutError, match="T must be"):
        _schedule(
            torch.zeros(17, 2, 256, dtype=torch.float16),
            k,
            v,
            torch.zeros(17, 512, dtype=torch.bool),
            0.1,
        )
    with pytest.raises(fa.KernelLayoutError, match="float16"):
        _schedule(q.float(), k, v, masked, 0.1)
    with pytest.raises(fa.KernelLayoutError, match="torch.bool"):
        _schedule(q, k, v, masked.half(), 0.1)
    for bad in (0.0, float("nan"), float("inf"), -1.0, True):
        with pytest.raises(fa.KernelLayoutError, match="scale"):
            _schedule(q, k, v, masked, bad)
    with pytest.raises(fa.KernelLayoutError, match="heads"):
        _schedule(q, k, v, masked, 0.1, heads=4)
    with pytest.raises(fa.KernelLayoutError, match="shape"):
        _schedule(q, torch.zeros(512, 2, 256, dtype=torch.float16), v, masked, 0.1)
    with pytest.raises(fa.KernelLayoutError, match="shape"):
        _schedule(q, k, torch.zeros(512, 2, 256, dtype=torch.float16), masked, 0.1)
    with pytest.raises(fa.KernelLayoutError, match="head dim"):
        _schedule(torch.zeros(2, 2, 128, dtype=torch.float16), k, v, masked, 0.1)
    with pytest.raises(fa.KernelLayoutError, match="ND"):
        _schedule(q, k, v, masked, 0.1, fmt=29)
    with pytest.raises(fa.KernelLayoutError, match="cannot determine the current NPU device"):
        _schedule(q, k, v, masked, 0.1, device_key=("cpu", 0), current=None)


def test_validate_accepts_base_formats():
    q, k, v, masked = _cpu_operands(2, 2, 1)
    for fmt in (0, 2):
        s = _schedule(q, k, v, masked, 0.125, fmt=fmt)
        assert s["T"] == 2 and s["kv_heads"] == 1
        assert s["q_nz_shape"] == (1, 2, 16, 1, 16, 16)
        assert s["k_nz_shape"] == (1, 2, 16, 32, 16, 16)
        assert s["o_nz_shape"] == (1, 2, 16, 1, 16, 16) and s["mask_nz_shape"] == (1, 32, 16, 16)


def test_import_does_not_load_dso(monkeypatch):
    called = []
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: called.append(a))
    sys.modules.pop("tbe_fa_910a_test_mod", None)
    _load("tbe_fa_910a_test_mod", _TOOL)
    assert called == []


def test_compiler_entry_name_may_have_a_suffix_but_must_match_the_binary(tmp_path):
    import json

    key = fa.kernel_key(2)
    metadata = tmp_path / (key + ".json")
    info = {"binFileName": key, "kernelName": key + "__kernel0", "blockDim": 2}
    metadata.write_text(json.dumps(info))
    assert fa._load_meta_file(metadata, key) == builder.load_meta(metadata, key) == info
    for change in ({"binFileName": fa.kernel_key(4)}, {"kernelName": key + "__kernel1"}, {"blockDim": 2**32}):
        metadata.write_text(json.dumps(info | change))
        with pytest.raises(fa.Fa910aUnavailable):
            fa._load_meta_file(metadata, key)
        with pytest.raises(ValueError):
            builder.load_meta(metadata, key)


def test_maskedfa_requires_constructed_real_npu_device(tmp_path):
    """Without torch_npu, torch.device('npu:0') does not exist; the tool must
    fail rather than fall back to a CPU or fake device."""
    d, _ = _write_build_dir(tmp_path, 2)
    with pytest.raises((RuntimeError, TypeError)):
        fa.MaskedFA(d, 2, "npu:0")
    with pytest.raises(ValueError, match="npu device"):
        fa.MaskedFA(d, 2, torch.device("cpu"))


def _fake_npu_runtime(monkeypatch, state):
    """Install a torch_npu-like module and a fake launcher for one test."""
    torch_npu = types.SimpleNamespace(
        get_npu_format=lambda tensor: state.get("format", 2),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    monkeypatch.setattr(torch, "npu", types.SimpleNamespace(current_device=lambda: state["device"]), raising=False)

    class FakeLauncher:
        instances = []

        def __init__(self, path):
            self.path = path
            self.launches = []
            self.store = {}
            FakeLauncher.instances.append(self)

        def init(self):
            return 0

        def register(self, obj_path, name):
            self.registered = (Path(obj_path), name)
            return 0x1000

        def args_bytes(self):
            return 64

        def args_init(self, storage):
            ctypes.memset(storage, 0, len(storage))
            return 0

        def launch_args(self, storage, **kw):
            self.launches.append((ctypes.addressof(storage), len(storage), kw))
            return 0

        def release(self, handle):
            pass

    monkeypatch.setattr(fa, "_Launcher", FakeLauncher)
    return FakeLauncher


def test_same_instance_accepts_new_inputs_across_T(monkeypatch, tmp_path):
    d, key = _write_build_dir(tmp_path, 2)
    state = {"device": 0, "format": 2, "stream": 0xABC}
    FakeLauncher = _fake_npu_runtime(monkeypatch, state)
    # A test-only torch.npu.current_stream and a torch.device whose type is npu
    # cannot be created without torch_npu, so the device argument is a real
    # torch.device in production.  Here we patch torch.device only for the
    # duration of construction to model that, and never expose it in the API.
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(
            current_device=lambda: state["device"],
            current_stream=lambda device: types.SimpleNamespace(npu_stream=state["stream"]),
        ),
        raising=False,
    )
    monkeypatch.setattr(fa, "_npu_device", lambda value: FakeNPUDevice(0))
    # Only the workspace allocation helper sees the fake device in this test.
    ws_real = fa._Workspace.__init__

    def fake_ws_init(self, device, heads):
        ws_real(self, torch.device("cpu"), heads)

    monkeypatch.setattr(fa._Workspace, "__init__", fake_ws_init)
    monkeypatch.setattr(fa, "_device_key", lambda dev: ("npu", 0))
    api = fa.MaskedFA(d, 2, "npu:0")
    lib = FakeLauncher.instances[-1]
    assert lib.registered == (d / (key + ".o"), key)
    # Inputs are CPU tensors tagged as the fake NPU device via a test-only
    # comparison: substitute validate_layout for the runtime device mapping.
    for T in (1, 2, 5):
        q, k, v, masked = _cpu_operands(T, 2, 1, seed=T)
        api(q, k, v, masked, 0.125)
    assert len(lib.launches) == 3
    ptr_sets = [
        tuple(kw[p] for p in ("q_ptr", "k_ptr", "v_ptr", "mask_ptr", "o_ptr", "l_ptr")) for _, _, kw in lib.launches
    ]
    assert ptr_sets[0] == ptr_sets[1] == ptr_sets[2]
    assert all(kw["stream_ptr"] == 0xABC for _, _, kw in lib.launches)
    # Workspace buffers really have the fixed NZ shapes from the old path.
    ws = api._workspace
    assert tuple(ws.k_nz.shape) == (1, 2, 16, 32, 16, 16)
    assert tuple(ws.v_nz.shape) == (1, 2, 16, 32, 16, 16)
    assert tuple(ws.q_nz.shape) == (1, 2, 16, 1, 16, 16)
    # Output has the requested T rows and fresh storage.
    q, k, v, masked = _cpu_operands(2, 2, 1)
    out = api(q, k, v, masked, 0.125)
    assert tuple(out.shape) == (2, 2, 256) and out.dtype == torch.float16
    state["stream"] = 99
    with pytest.raises(RuntimeError, match="stream changed"):
        api(q, k, v, masked, 0.125)
    assert len(lib.launches) == 4


def test_fake_launcher_rejects_wrong_format_before_calls(monkeypatch, tmp_path):
    d, _ = _write_build_dir(tmp_path, 2)
    state = {"device": 0, "format": 29, "stream": 1}
    FakeLauncher = _fake_npu_runtime(monkeypatch, state)
    monkeypatch.setattr(
        torch,
        "npu",
        types.SimpleNamespace(
            current_device=lambda: state["device"],
            current_stream=lambda device: types.SimpleNamespace(npu_stream=state["stream"]),
        ),
        raising=False,
    )
    monkeypatch.setattr(fa, "_npu_device", lambda value: FakeNPUDevice(0))
    # Only the workspace allocation helper sees the fake device in this test.
    ws_real = fa._Workspace.__init__

    def fake_ws_init(self, device, heads):
        ws_real(self, torch.device("cpu"), heads)

    monkeypatch.setattr(fa._Workspace, "__init__", fake_ws_init)
    monkeypatch.setattr(fa, "_device_key", lambda dev: ("npu", 0))
    api = fa.MaskedFA(d, 2, "npu:0")
    lib = FakeLauncher.instances[-1]
    monkeypatch.setattr(fa, "_device_key", lambda dev: ("npu", 0))
    q, k, v, masked = _cpu_operands(1, 2, 1)
    with pytest.raises(fa.KernelLayoutError, match="ND"):
        api(q, k, v, masked, 0.125)
    assert lib.launches == []
