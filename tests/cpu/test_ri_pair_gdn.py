# SPDX-License-Identifier: Apache-2.0
"""Host ABI, intermediate state and replay isolation for the synthetic TP8 pair."""

import ctypes as ct
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fused_gdn import FakeBackend, SilentBackend
from test_probe_ri_pair_tp8 import _exercise_pair
from tools import probe_ri_joined_tp8_910a as joined
from tools import probe_ri_pair_tp8_910a as probe
from tools import ri_pair_gdn_910a as ri


# Compile the actual host source with a tiny runtime stub. No CANN, device
# code, external headers, libraries or prebuilt artifacts are needed here.
_RUNTIME = r"""
#define RT_DEV_BINARY_MAGIC_ELF 1
typedef struct { unsigned magic; const void *data; size_t length; } rtDevBinary_t;
typedef struct { void *args; unsigned argsSize; } rtArgsEx_t;
typedef void *rtStream_t;
static int rtDevBinaryRegister(rtDevBinary_t *b, void **h) {
    *h = b->length ? (void *)b->data : NULL;
    return !*h;
}
static int rtFunctionRegister(void *h, const char *a, const char *b, void *d, int n) {
    return !h || a != b || d || n;
}
static rtArgsEx_t *saved[2];
static int rtKernelLaunchWithFlagV2(const char *stub, uint32_t blocks, rtArgsEx_t *info,
                                  void *a, void *stream, int b, void *c) {
    if (!stub || blocks != 32 || !info || info->argsSize != 9 * sizeof(void *) || a || b || c) return 19;
    if ((uintptr_t)stream == 99) return 27;
    saved[(uintptr_t)stream == 80] = info;
    return 0;
}
void *read_saved(unsigned index, unsigned k) { return ((void **)saved[index]->args)[k]; }
"""


@pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("cc"), reason="Linux host C compiler")
def test_persistent_descriptors_in_actual_launcher(tmp_path):
    source = Path(__file__).resolve().parents[2] / "native/fused_gdn/launch.c"
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/kernel.h").write_text("")
    (tmp_path / "rt_external_kernel.h").write_text(_RUNTIME)
    (tmp_path / "gdn_recurrent.o").write_bytes(b"stub")
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-Wall", "-Werror", "-fPIC", "-shared", "-I.", str(source), "-o", "host.so"],
        cwd=tmp_path,
        check=True,
    )
    lib = ct.CDLL(str(tmp_path / "host.so"))
    ri._bind(lib)
    lib.read_saved.restype = ct.c_void_p
    size = lib.gdn_tp8_bytes()
    assert 0 < size < 4096
    warm, cap = ct.create_string_buffer(size), ct.create_string_buffer(size)
    args = (ct.c_void_p * 9)(*range(32, 320, 32))
    submit = lib.gdn_tp8_record
    assert submit(warm, size, args, 9, 70) == -1
    assert lib.gdn_init() == lib.gdn_init() == 0
    for ptr, length, count, stream in (
        (None, size, 9, 70),
        (ct.byref(warm, 1), size, 9, 70),
        (warm, size + 1, 9, 70),
        (warm, size, 8, 70),
        (warm, size, 9, 0),
    ):
        assert submit(ptr, length, args, count, stream) == -1
    assert submit(warm, size, None, 9, 70) == -1
    for invalid in (0, 33, args[1]):
        args[0] = invalid
        assert submit(warm, size, args, 9, 70) == -1
    args[0] = 32
    assert submit(warm, size, args, 9, 99) == 27
    assert submit(warm, size, args, 9, 70) == 0
    args[0] = 320
    assert submit(cap, size, args, 9, 80) == 0
    args[0] = 352
    # Neither pointer list nor launch metadata may depend on the stack or p.
    assert [lib.read_saved(0, i) for i in range(9)] == list(range(32, 320, 32))
    assert [lib.read_saved(1, i) for i in range(9)] == [320, *range(64, 320, 32)]


class _CpuLib:
    def __init__(self):
        self.saved = {}
        self.steps = 0
        self.kernel = FakeBackend()

    @staticmethod
    def gdn_tp8_bytes():
        return 128

    def gdn_tp8_record(self, cmd, size, pointers, count, stream):
        assert size == 128 and count == 9 and stream in (70, 80)
        key = ct.addressof(cmd)
        assert key not in self.saved
        self.saved[key] = stream, tuple(pointers)
        self.execute(tuple(pointers), False)
        return 0

    def execute(self, pointers, replay):
        assert len(set(pointers)) == 9 and all(p % 32 == 0 for p in pointers)
        params = torch.frombuffer((ct.c_int32 * 4).from_address(pointers[-1]), dtype=torch.int32)
        assert params.tolist() == [1, 4, 128, 128]
        vector, state = (1, 4, 128), (4, 128, 128)
        tensors = []
        for p, shape in zip(pointers[:-1], [vector] * 3 + [(8,)] * 2 + [state, state, vector], strict=True):
            data = (ct.c_float * torch.Size(shape).numel()).from_address(p)
            tensors.append(torch.frombuffer(data, dtype=torch.float32).view(shape))
        assert not tensors[3][4:].any() and not tensors[4][4:].any()
        if replay:
            assert torch.isnan(tensors[6]).all() and torch.isnan(tensors[7]).all()
            assert all(torch.isfinite(t).all() for t in tensors[:6])
            self.steps += 1
        self.kernel.launch(*tensors, params, 32)

    def install_replay(self, plan):
        if plan.n == 2:
            assert plan.steps[0].column is plan.steps[1].source
        for step in plan.steps:
            stream, saved = self.saved[ct.addressof(step.capture)]
            assert stream == 80 and self.saved[ct.addressof(step.warmup)] == (70, saved)
            # Reissue solely from the nine addresses saved at capture.
            step.submit = lambda region, p=saved: self.execute(p, True)


def _driver(gdn, lib, backend=None):
    f = load_overlay("attention/fused_gdn_910a.py")
    driver = ri.Driver(gdn, f, backend or FakeBackend(), lib)
    driver.install_replay = lib.install_replay
    return driver


@pytest.mark.parametrize("fault", [None, "raw", "prefix", "padding", "gdn-peer"])
def test_two_blocks_share_no_writable_recurrence_storage(monkeypatch, fault):
    lib = _CpuLib()
    _exercise_pair(monkeypatch, True, fault, partial(_driver, lib=lib))
    if fault is None:
        assert len(lib.saved) == 12 and lib.steps == 48
        # Only two states are shared: token zero feeds token one in each layer.
        buffers = [p for stream, ptrs in lib.saved.values() if stream == 80 for p in ptrs]
        assert len(buffers) == 54 and len(set(buffers)) == 52


@pytest.mark.parametrize("fault", ["peer", "bad_result", "second_launch", "existing", "no_store", "small_drift"])
def test_failure_does_not_publish_a_prefix(fault):
    gdn = load_overlay("attention/gdn_910a.py")
    backend = SilentBackend() if fault == "bad_result" else FakeBackend()
    if fault == "second_launch":
        backend.fail_after = 1
    if fault == "small_drift":
        launch = backend.launch

        def drift(*args):
            launch(*args)
            args[7][0, 0, 0] += 5e-5

        backend.launch = drift
    driver = _driver(gdn, _CpuLib(), backend)
    if fault == "existing":
        old = gdn._fused_ssm = object()
        with pytest.raises(ValueError, match="Existing"), driver.synthetic_reference(lambda errors: {}):
            pytest.fail("hook replaced")
        assert gdn._fused_ssm is old
        gdn._fused_ssm = None
        return
    state = torch.full((4, 128, 128), 0.02)
    before = state.clone()
    v = torch.full((2, 4, 128), 0.01)
    gate = torch.full((2, 4), 0.5)
    saved = []
    store = None if fault == "no_store" else lambda i, s: saved.append(s.clone())
    with (
        pytest.raises(RuntimeError, match="pre-commit"),
        driver.synthetic_reference(lambda errors: {1: ["bad prefix"]} if fault == "peer" else {}),
    ):
        gdn._ssm_run(state, v, v, v, gate, gate, store_prefix=store)
    assert not saved and torch.equal(state, before) and gdn._fused_ssm is None


@pytest.mark.parametrize(
    "fault", ["source", "rebind", "params", "pointer", "stream", "size", "status", "dtype", "alias"]
)
def test_reject_invalid_descriptor_or_launch(monkeypatch, fault):
    lib = _CpuLib()
    if fault == "size":
        lib.gdn_tp8_bytes = lambda: 8192
        with pytest.raises(RuntimeError, match="descriptor size"):
            ri._Step(lib, torch.empty(4, 128, 128))
        return
    if fault == "dtype":
        with pytest.raises(ValueError, match="FP32"):
            ri.Recurrence(NS(lib=lib), 2, torch.empty(4, 128, 128).half())
        return
    step = ri._Step(lib, torch.empty(4, 128, 128))
    if fault in ("stream", "status", "alias"):
        stream = 70 if fault == "status" else 777
        monkeypatch.setattr(torch, "npu", NS(current_stream=lambda d: NS(npu_stream=stream)), raising=False)
        lib.gdn_tp8_record = lambda *a: 31
        with pytest.raises(RuntimeError, match="failed: 31" if fault == "status" else "recording stream"):
            step.submit(
                NS(execution=NS(npu_stream=70), capture_stream=NS(npu_stream=70 if fault == "alias" else 80))
            )
        return
    if fault == "source":
        step.source = step.column
    elif fault == "rebind":
        step.beta.data = step.beta.clone()
    elif fault == "pointer":
        step.pointers[3] = step.pointers[1]
    else:
        step.params[0] = 2
    with pytest.raises(RuntimeError, match="operand|shape parameters"):
        step.check_storage()
    assert not lib.saved


@pytest.mark.parametrize("fault", [None, "missing", "nan", "count", "wrong-mode", "too-large"])
def test_eight_rank_fused_gdn_report(tmp_path, fault):
    for rank in range(8):
        stats = dict(probe.GDN_EXPECTED, gdn_max_abs_raw=rank * 1e-7, gdn_max_abs_prefix=(8 - rank) * 1e-7)
        if rank == 3:
            if fault == "missing":
                del stats["gdn_max_abs_raw"]
            elif fault == "nan":
                stats["gdn_max_abs_prefix"] = float("nan")
            elif fault == "too-large":
                stats["gdn_max_abs_raw"] = 2.1e-5
            elif fault == "count":
                stats["gdn_raw_checks"] -= 1
            elif fault == "wrong-mode":
                stats = probe.ORDERED_EXPECTED
        report = dict(rank=rank, layer=None, graphs=2, checks=10, rows=15, max_abs=0.001, pair=stats)
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(report))
    if fault:
        with pytest.raises(RuntimeError, match="two-block report from rank 3"):
            joined._collect(tmp_path, None, True, True, True)
    else:
        summary = joined._collect(tmp_path, None, True, True, True)
        assert summary["synthetic_fused_gdn_pair_per_rank"] == probe.GDN_EXPECTED
        assert summary["gdn_max_abs_raw"] == 7e-7 and summary["gdn_max_abs_prefix"] == 8e-7


@pytest.mark.parametrize("fault", ["unordered", "model", "same-library", "directory"])
def test_fused_pair_cannot_change_model_mode(tmp_path, monkeypatch, fault, capsys):
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    for key in ("ASCEND_HOME_PATH", "VLLM_910A_RUNTIME"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    hc, moe = (tmp_path / p for p in ("hc.so", "moe.so"))
    hc.touch()
    moe.touch()
    args = ["--hc", str(hc), "--int8-moe", str(moe), "--pair-gdn", str(tmp_path if fault == "directory" else hc)]
    args += ["--model", "."] if fault == "model" else ["--synthetic"]
    args += ["--check-pair"] if fault == "unordered" else ["--check-pair", "--ordered-pair"]
    with pytest.raises(SystemExit):
        joined.main(args)
    error = capsys.readouterr().err
    assert ("requires" if fault in ("model", "unordered") else "distinct GDN library") in error
