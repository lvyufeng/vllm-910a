"""CPU tests for the optional fused GDN recurrence hook and native wrapper."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import load_overlay

from tools import probe_fused_gdn_910a as probe

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeBackend:
    """CPU recurrence matching native/fused_gdn contract and pointer usage."""

    def __init__(self):
        self.library = "fake-lib910a-gdn.so"
        self.error = RuntimeError
        self.launches = []
        self.fail_after = None

    def device(self):
        return torch.device("cpu")

    def launch(self, q, k, v, decay, beta, state_in, state_out, out, params, blocks):
        if self.fail_after is not None and len(self.launches) >= self.fail_after:
            raise self.error("injected launch failure")
        tokens, heads, kd = q.shape
        vd = v.shape[2]
        assert params.tolist() == [tokens, heads, vd, kd]
        assert out.shape == (tokens, heads, vd)
        self.launches.append(
            {
                "tokens": tokens,
                "heads": heads,
                "state_in": state_in.data_ptr(),
                "state_out": state_out.data_ptr(),
                "blocks": blocks,
            }
        )
        state = state_in.detach().clone()
        decay_flat = decay.reshape(-1)
        beta_flat = beta.reshape(-1)
        for t in range(tokens):
            g = decay_flat[t * heads : (t + 1) * heads].view(heads, 1, 1)
            b = beta_flat[t * heads : (t + 1) * heads].view(heads, 1)
            state.mul_(g)
            proj = torch.einsum("hvk,hk->hv", state, k[t])
            vhat = (v[t] - proj) * b
            state = state + vhat.unsqueeze(-1) * k[t].unsqueeze(1)
            out[t].copy_(torch.einsum("hvk,hk->hv", state, q[t]))
        state_out.copy_(state)


class SilentBackend(FakeBackend):
    """Returns zero output and leaves state unchanged."""

    def launch(self, q, k, v, decay, beta, state_in, state_out, out, params, blocks):
        self.launches.append({"tokens": int(q.shape[0])})
        out.zero_()
        state_out.copy_(state_in)


class FailBackend(FakeBackend):
    def launch(self, q, k, v, decay, beta, state_in, state_out, out, params, blocks):
        raise self.error("injected failure")


@pytest.fixture(scope="module")
def modules():
    gdn = load_overlay("attention/gdn_910a.py")
    fused = load_overlay("attention/fused_gdn_910a.py")
    return gdn, fused


@pytest.fixture
def enabled(modules, monkeypatch, tmp_path):
    gdn, fused = modules
    backend = FakeBackend()
    monkeypatch.setattr(fused, "_load_backend", lambda library: backend)
    path = tmp_path / "lib910a_gdn.so"
    path.write_bytes(b"fake")
    backend.library = str(path.resolve())
    backend.error = fused._LaunchError
    stats = fused.install(path)
    yield gdn, fused, backend, stats
    fused.uninstall()


def _reference_forward(gdn, layer, md, x, b, a, z=None):
    copied = copy.deepcopy(layer)
    saved = gdn._fused_ssm
    gdn._fused_ssm = None
    try:
        out = probe.run_forward(gdn, copied, md, x, b, a, z)
    finally:
        gdn._fused_ssm = saved
    return out, copied


def test_standalone_gdn_does_not_import_fused_gdn():
    code = (
        "import sys; sys.path.insert(0, 'tests/cpu'); "
        "from helpers import load_overlay; "
        "gdn = load_overlay('attention/gdn_910a.py'); "
        "assert gdn._fused_ssm is None; "
        "assert not any(m.endswith('fused_gdn_910a') for m in sys.modules); "
        "print('standalone-ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "standalone-ok"


def test_install_uninstall_and_stats_shape(modules, monkeypatch, tmp_path):
    gdn, fused = modules
    baseline = fused.stats()
    assert baseline["installed"] is False
    assert baseline["calls"] == 0 and isinstance(baseline["calls"], int)
    assert gdn._fused_ssm is None

    backend = FakeBackend()
    backend.error = fused._LaunchError
    monkeypatch.setattr(fused, "_load_backend", lambda library: backend)
    with pytest.raises(FileNotFoundError):
        fused.install(tmp_path)
    library = tmp_path / "lib910a_gdn.so"
    library.write_bytes(b"fake")
    stats = fused.install(tmp_path)
    assert stats["installed"] is True and stats["calls"] == 0
    assert stats["library"] == str(library.resolve())
    assert gdn._fused_ssm is not None
    previous = fused.uninstall()
    assert previous["installed"] is True
    assert gdn._fused_ssm is None
    assert fused.stats()["installed"] is False
    fused.uninstall()


def test_recurrent_ri_hook_conditions(modules):
    gdn, _fused = modules
    calls = []

    def ri(*args, **kwargs):
        calls.append((args, kwargs))
        return "ri-result"

    layer = _RiLayer(ri)
    qkv = torch.zeros(1, 3)
    result = gdn._recurrent(
        layer, "conv", "state", qkv, "b", "a", True, conv_offset=0, spec_conv=False, store="s"
    )
    assert result == "ri-result"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("conv", "state", qkv, "b", "a")
    assert kwargs == {"conv_offset": 0, "spec_conv": False, "store": "s"}

    calls.clear()
    wide = torch.zeros(2, 3)
    result = gdn._recurrent(
        layer, "conv", "state", wide, "b", "a", True, conv_offset=1, spec_conv=True, store="s"
    )
    assert result == "ri-result" and len(calls) == 1
    assert calls[0][1] == {"conv_offset": 1, "spec_conv": True, "store": "s"}

    for initial, spec_conv, tokens in ((True, False, 2), (False, False, 1), (False, True, 2)):
        calls.clear()
        qkv = torch.zeros(tokens, 3)
        with pytest.raises(AttributeError):
            gdn._recurrent(layer, "conv", "state", qkv, "b", "a", initial, spec_conv=spec_conv)
        assert calls == []


class _RiLayer:
    def __init__(self, ri):
        self._ri_recurrent_910a = ri


def test_non_spec_forward_matches_fallback(enabled):
    gdn, fused, backend, _ = enabled
    layer, steps = probe.non_spec_script(device="cpu", dtype=torch.float16)
    metrics = probe.compare_script(
        gdn, fused, backend.library, layer, steps, atol=2e-3, rtol=1e-2
    )
    assert metrics["ok"], metrics
    assert metrics["state_changed"] is True
    assert metrics["max_abs_output"] < 5e-3
    assert metrics["max_abs_ssm"] < 5e-4
    # Two prefills (2 and 3 tokens) plus two single-token decodes.
    stats = metrics["stats"]
    assert stats["calls"] == 4
    assert stats["fused_segments"] == 4
    assert stats["fused_launches"] == 4
    assert stats["fused_tokens"] == 7
    assert stats["attempts"] == 4 and stats["fallbacks"] == 0


def test_spec_k1_rollback_and_single_token_row_match_fallback(enabled):
    gdn, fused, backend, _ = enabled
    layer, steps = probe.spec_script(device="cpu", dtype=torch.float16)
    metrics = probe.compare_script(
        gdn, fused, backend.library, layer, steps, atol=2e-3, rtol=1e-2
    )
    assert metrics["ok"], metrics
    assert metrics["state_changed"] is True
    stats = metrics["stats"]
    # Four 2-token rows (two per step) and one 1-token row.
    assert stats["calls"] == 5
    assert stats["fused_launches"] == 9
    assert stats["fused_tokens"] == 9
    assert stats["attempts"] == 5 and stats["fallbacks"] == 0


def test_unsupported_shape_falls_back_without_kernel_call(enabled):
    gdn, fused, backend, _ = enabled
    layer = probe.make_layer(seed=4, dk=64, dv=64, device="cpu", dtype=torch.float32)
    gen = torch.Generator().manual_seed(404)
    x, a, b, z = probe._inputs(layer, 2, gen, "cpu", torch.float32)
    md = probe.make_metadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_actual_tokens=2,
        has_initial_state=torch.tensor([False]),
        prefill_state_indices=torch.tensor([1]),
        prefill_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False]),
    )
    reference, _ = _reference_forward(gdn, layer, md, x, b, a, z)
    out = probe.run_forward(gdn, layer, md, x, b, a, z)
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
    stats = fused.stats()
    assert stats["calls"] == 0
    assert stats["attempts"] == 1 and stats["fallbacks"] == 1
    assert stats["fallback_reasons"] == {"head_dim=64": 1}
    assert not backend.launches


def test_non_contiguous_state_falls_back_without_mutation(enabled):
    gdn, fused, backend, _ = enabled
    gen = torch.Generator().manual_seed(405)
    heads, dv, dk = 4, 128, 128
    base = torch.randn(heads, dv, dk * 2, generator=gen)
    state = base[..., ::2]
    assert not state.is_contiguous()
    q = torch.randn(1, heads, dk, generator=gen)
    k = torch.randn(1, heads, dk, generator=gen)
    v = torch.randn(1, heads, dv, generator=gen)
    decay = torch.rand(1, heads, generator=gen) * 0.4 + 0.55
    beta = torch.sigmoid(torch.randn(1, heads, generator=gen))
    state_before = state.clone()
    reference_state = state_before.clone()
    saved = gdn._fused_ssm
    gdn._fused_ssm = None
    try:
        reference = gdn._ssm_run(reference_state, q, k, v, decay, beta)
    finally:
        gdn._fused_ssm = saved
    out = gdn._ssm_run(state, q, k, v, decay, beta)
    torch.testing.assert_close(out, reference, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(state, reference_state, atol=1e-3, rtol=1e-3)
    stats = fused.stats()
    assert stats["calls"] == 0 and stats["fallbacks"] == 1
    assert stats["fallback_reasons"] == {"state_not_contiguous": 1}
    assert not backend.launches


def test_non_128_value_dim_falls_back_without_kernel_call(enabled):
    gdn, fused, backend, _ = enabled
    gen = torch.Generator().manual_seed(408)
    heads, dv, dk = 4, 96, 128
    state = torch.randn(heads, dv, dk, generator=gen) * 0.1
    q = torch.randn(1, heads, dk, generator=gen)
    k = torch.randn(1, heads, dk, generator=gen)
    v = torch.randn(1, heads, dv, generator=gen)
    decay = torch.rand(1, heads, generator=gen) * 0.4 + 0.55
    beta = torch.sigmoid(torch.randn(1, heads, generator=gen))
    state_before = state.clone()
    saved = gdn._fused_ssm
    gdn._fused_ssm = None
    try:
        reference_state = state_before.clone()
        reference = gdn._ssm_run(reference_state, q, k, v, decay, beta)
    finally:
        gdn._fused_ssm = saved
    out = gdn._ssm_run(state, q, k, v, decay, beta)
    torch.testing.assert_close(out, reference, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(state, reference_state, atol=1e-3, rtol=1e-3)
    stats = fused.stats()
    assert stats["calls"] == 0 and stats["fallbacks"] == 1
    assert stats["fallback_reasons"] == {"value_dim=96": 1}
    assert not backend.launches


def test_launch_failure_raises_without_fallback_or_mutation(modules, monkeypatch, tmp_path):
    gdn, fused = modules
    backend = FailBackend()
    backend.error = fused._LaunchError
    monkeypatch.setattr(fused, "_load_backend", lambda library: backend)
    library = tmp_path / "lib910a_gdn.so"
    library.write_bytes(b"fake")
    fused.install(library)
    try:
        gen = torch.Generator().manual_seed(406)
        heads, dv, dk = 4, 128, 128
        state = torch.randn(heads, dv, dk, generator=gen) * 0.1
        q = torch.randn(1, heads, dk, generator=gen)
        k = torch.randn(1, heads, dk, generator=gen)
        v = torch.randn(1, heads, dv, generator=gen)
        decay = torch.rand(1, heads, generator=gen) * 0.4 + 0.55
        beta = torch.sigmoid(torch.randn(1, heads, generator=gen))
        state_before = state.clone()
        with pytest.raises(fused._LaunchError, match="injected failure"):
            gdn._ssm_run(state, q, k, v, decay, beta)
        # No fallback re-computation happened and in-place state is untouched.
        assert torch.equal(state, state_before)
        stats = fused.stats()
        assert stats["calls"] == 0
        assert stats["attempts"] == 1 and stats["fallbacks"] == 0
        assert stats["errors"] == 1
        assert any(key.startswith("launch_error: ") for key in stats["fallback_reasons"])
    finally:
        fused.uninstall()


def test_partial_store_launch_failure_does_not_commit(enabled):
    gdn, fused, backend, _ = enabled
    backend.fail_after = 1
    gen = torch.Generator().manual_seed(407)
    heads, dv, dk = 4, 128, 128
    state = torch.randn(heads, dv, dk, generator=gen) * 0.1
    q = torch.randn(2, heads, dk, generator=gen)
    k = torch.randn(2, heads, dk, generator=gen)
    v = torch.randn(2, heads, dv, generator=gen)
    decay = torch.rand(2, heads, generator=gen) * 0.4 + 0.55
    beta = torch.sigmoid(torch.randn(2, heads, generator=gen))
    state_before = state.clone()
    stored = []
    with pytest.raises(fused._LaunchError, match="injected launch failure"):
        gdn._ssm_run(
            state,
            q,
            k,
            v,
            decay,
            beta,
            store_prefix=lambda index, step_state: stored.append(step_state.clone()),
        )
    # One native launch happened before the second failed; the work clone was
    # discarded, no slot callback fired and the caller's state stayed intact.
    assert len(backend.launches) == 1
    assert stored == []
    assert torch.equal(state, state_before)
    stats = fused.stats()
    assert stats["calls"] == 0 and stats["errors"] == 1 and stats["fallbacks"] == 0


def test_verify_metrics_and_no_caller_state_changes(enabled, tmp_path):
    gdn, fused, backend, _ = enabled
    layer, steps = probe.non_spec_script(device="cpu", dtype=torch.float16)
    conv_before = [t.clone() for t in layer.kv_cache[0]]
    ssm_before = [t.clone() for t in layer.kv_cache[1]]
    fused.uninstall()
    library = tmp_path / "lib910a_gdn.so"
    library.write_bytes(b"fake")
    stats = fused.install(library, verify=True)
    assert stats["verified"] is True
    assert stats["verify"]["passed"] is True
    assert stats["verify"]["max_abs_output"] < 1e-3
    assert stats["verify"]["max_abs_state"] < 1e-3
    assert stats["verify"]["max_abs_store"] < 1e-3
    assert stats["calls"] == 0  # verification does not pollute counters
    for before, after in zip(conv_before, layer.kv_cache[0]):
        assert torch.equal(before, after)
    for before, after in zip(ssm_before, layer.kv_cache[1]):
        assert torch.equal(before, after)
    assert gdn._fused_ssm is not None
    fused.uninstall()


def test_verify_failure_leaves_hook_untouched(modules, monkeypatch, tmp_path):
    gdn, fused = modules
    good = FakeBackend()
    bad = SilentBackend()
    active = {"backend": good}
    monkeypatch.setattr(fused, "_load_backend", lambda library: active["backend"])
    library = tmp_path / "lib910a_gdn.so"
    library.write_bytes(b"fake")
    fused.install(library)
    hook = gdn._fused_ssm
    try:
        active["backend"] = bad
        with pytest.raises(RuntimeError, match="verify"):
            fused.install(library, verify=True)
        assert gdn._fused_ssm is hook
        assert fused.stats()["verified"] is None
    finally:
        fused.uninstall()


def test_verify_segment_compares_real_inputs_without_touching_state(enabled):
    gdn, fused, backend, _ = enabled
    gen = torch.Generator().manual_seed(409)
    heads, dv, dk = 4, 128, 128
    state = torch.randn(heads, dv, dk, generator=gen) * 0.1
    q = torch.randn(2, heads, dk, generator=gen)
    k = torch.randn(2, heads, dk, generator=gen)
    v = torch.randn(2, heads, dv, generator=gen)
    decay = torch.rand(2, heads, generator=gen) * 0.4 + 0.55
    beta = torch.sigmoid(torch.randn(2, heads, generator=gen))
    state_before = state.clone()
    before = fused.stats()
    metrics = fused.verify_segment(
        state, q, k, v, decay, beta, record_steps=True, atol=1e-5, rtol=1e-4
    )
    assert metrics["passed"] is True
    assert metrics["record_steps"] is True
    assert metrics["max_abs_output"] < 1e-3
    assert metrics["max_abs_state"] < 1e-3
    assert torch.equal(state, state_before)
    after = fused.stats()
    assert after["calls"] == before["calls"]
    assert after["fused_launches"] == before["fused_launches"]
    assert len(backend.launches) == 2


@pytest.mark.parametrize("spec", [False, True])
def test_worker_verifies_actual_segment_before_publishing(enabled, monkeypatch, spec):
    gdn, fused, backend, _ = enabled
    fused.install(backend.library, verify=True)
    gen = torch.Generator().manual_seed(479)
    state = torch.randn(4, 128, 128, generator=gen) * 0.1
    operands = [torch.randn(2, 4, 128, generator=gen) * 0.2 for _ in range(3)]
    operands.extend(torch.rand(2, 4, generator=gen) for _ in range(2))
    expected_state = state.clone()
    reference = gdn._ssm_eager(expected_state, *operands)
    commits = []
    store = (lambda j, s: commits.append(s.clone())) if spec else None
    got = gdn._ssm_run(state, *operands, store_prefix=store)
    torch.testing.assert_close(got, reference)
    torch.testing.assert_close(state, expected_state)
    assert len(commits) == 2 * int(spec)
    assert fused.stats()["verify_calls"] == fused.stats()["calls"] == 1

    # Simulate a bad kernel *after* install-time validation succeeded. Neither
    # the current state nor any new recovery slot may be published on failure.
    before = state.clone()
    monkeypatch.setattr(backend, "launch", SilentBackend().launch)
    with pytest.raises(RuntimeError, match="before commit"):
        gdn._ssm_run(state, *operands, store_prefix=store)
    assert torch.equal(state, before) and len(commits) == 2 * int(spec)
    assert fused.stats()["errors"] == 1
