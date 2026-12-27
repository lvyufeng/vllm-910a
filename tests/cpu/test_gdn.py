"""CPU tests for the pure-torch Ascend 910A GDN fallback."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F
from helpers import load_overlay

LK, LV, HK, HV, W = 2, 4, 6, 8, 4
QKV_DIM = 2 * LK * HK + LV * HV
SLOTS = 8


@pytest.fixture(scope="module")
def gdn():
    return load_overlay("attention/gdn_910a.py")


class _Conv:
    def __init__(self, gen):
        self.weight = torch.randn(QKV_DIM, 1, W, generator=gen)
        self.bias = None


class _Norm:
    def __init__(self, gen):
        self.weight = torch.randn(HV, generator=gen)
        self.eps = 1e-6
        self.activation = "sigmoid"
        self.norm_before_gate = True
        self.group_size = None


class _Layer:
    def __init__(self, seed=0, ds_conv=False, wide_conv=False, num_spec=0):
        gen = torch.Generator().manual_seed(seed)
        self.prefix = "gdn"
        self.num_k_heads = LK
        self.num_v_heads = LV
        self.tp_size = 1
        self.head_k_dim = HK
        self.head_v_dim = HV
        self.conv_kernel_size = W
        self.num_spec = num_spec
        self.activation = "silu"
        self.A_log = torch.randn(LV, generator=gen)
        self.dt_bias = torch.randn(LV, generator=gen)
        self.conv1d = _Conv(gen)
        self.norm = _Norm(gen)
        conv = torch.randn(SLOTS, W if wide_conv else W - 1, QKV_DIM, generator=gen)
        if ds_conv:
            conv = conv.transpose(-1, -2).contiguous()
        self.kv_cache = (
            conv,
            torch.randn(SLOTS, LV, HV, HK, generator=gen),
        )


def _md(**overrides):
    base = {
        "num_prefills": 0,
        "num_prefill_tokens": 0,
        "num_decodes": 0,
        "num_decode_tokens": 0,
        "num_spec_decodes": 0,
        "num_spec_decode_tokens": 0,
        "num_actual_tokens": 0,
        "checkpoint": None,
        "has_initial_state": None,
        "spec_sequence_masks": None,
        "spec_query_start_loc": None,
        "non_spec_query_start_loc": None,
        "spec_state_indices_tensor": None,
        "non_spec_state_indices_tensor": None,
        "spec_token_indx": None,
        "non_spec_token_indx": None,
        "num_accepted_tokens": None,
    }
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _run(gdn, layer, md, x, b, a, z=None, out=None):
    if out is None:
        out = torch.full((x.shape[0], layer.num_v_heads // layer.tp_size, layer.head_v_dim), float("nan"))
    gdn.forward_core_910a(layer, x, b, a, out, z=z, metadata=md)
    return out


@pytest.mark.parametrize("rows", [0, 1, 4, 5, 9, 16, 128])
def test_gdn_sum_norm_and_gate_preserve_head_boundaries(gdn, rows):
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(rows, 4, 256, generator=generator)[..., ::2]
    if rows:
        x[0, 0].zero_()
        x[0, 1, 127] = 65504
    actual = gdn._sum_squares(x)
    expected = x.double().square().sum(-1, keepdim=True)
    torch.testing.assert_close(actual.double(), expected, rtol=4e-7, atol=0)
    norm = _Norm(generator)
    norm.weight = torch.randn(128, generator=generator).half()
    z = torch.randn(rows, 4, 128, generator=generator).half()
    gated = gdn._gated_norm(norm, x, z)
    ref = x.double() * torch.rsqrt(expected / 128 + norm.eps) * norm.weight.double() * torch.sigmoid(z.double())
    torch.testing.assert_close(gated.double(), ref, rtol=6e-7, atol=1e-8)


@pytest.mark.parametrize("heads", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8, 9, 17])
def test_gdn_reduction_bounds_head_rows_without_mixing_tokens(gdn, monkeypatch, heads, rows):
    x = torch.randn(rows, heads, 256, generator=torch.Generator().manual_seed(7))[..., ::2]
    before = x.clone()
    counts = []
    tile = gdn._sum_head_tile

    def observe(value):
        counts.append(value.numel() // 128)
        return tile(value)

    monkeypatch.setattr(gdn, "_sum_head_tile", observe)
    result = gdn._sum_squares(x)
    assert max(counts) <= 8 and sum(counts) == rows * heads
    assert len(counts) == (rows * heads + 7) // 8
    assert torch.equal(x, before)
    assert torch.equal(result, torch.stack([tile(token) for token in x]))


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 128])
def test_norm_shape_controls_only_reduce_one_head(gdn, rows):
    from tools.probe_gdn_910a import _aligned_squares, _pairwise_squares, compare_squares

    gen = torch.Generator().manual_seed(76)
    sample = dict(conv=torch.randn(5, 1024, generator=gen).half(), recurrent=torch.randn(5, 4, 128, generator=gen))
    for key, result in compare_squares(gdn, sample, rows, 2).items():
        assert key in ("q", "k", "out") and len(result["input"]) == 32
        assert set(result["methods"]) == {"runtime", "two64", "aligned8", "pairwise"}
        assert all(m["variants"] == 1 and not m["varying_heads"] for m in result["methods"].values())
    x = torch.randn(rows, 2, 256, generator=gen)[..., ::2]
    x[0, 0].zero_()
    x[0, 1, -1] = 65504
    for method in (_aligned_squares, _pairwise_squares):
        actual = method(x)
        torch.testing.assert_close(actual.double(), x.double().square().sum(-1, keepdim=True), rtol=6e-7, atol=0)
        assert torch.equal(actual[:1], method(x[:1]))


def test_fixed_shard_probe_matches_fresh_tp8_forward(gdn):
    from tools.probe_gdn_910a import check_squares, compare_shard, norm_inputs, repeat, stages

    gen = torch.Generator().manual_seed(910)
    layer = _Layer()
    layer.tp_size, layer.num_k_heads, layer.num_v_heads = 8, 16, 32
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv1d.weight = torch.randn(1024, 1, 4, generator=gen).half()
    layer.norm.weight = torch.randn(128, generator=gen).half()
    layer.kv_cache = (torch.full((2, 3, 1024), float("nan")).half(), torch.full((2, 4, 128, 128), float("nan")))
    packed = torch.randn(5, 1536, generator=gen).half()
    ba = torch.randn(5, 8, generator=gen).half()
    md = _md(
        num_prefills=1,
        num_actual_tokens=5,
        prefill_query_start_loc=[0, 5],
        prefill_state_indices=[1],
        prefill_has_initial_state=[False],
    )
    out = torch.empty(5, 4, 128, dtype=torch.float16)
    _run(gdn, layer, md, packed[:, :1024], *ba.chunk(2, -1), z=packed[:, 1024:], out=out)
    row = stages(gdn, layer, packed, ba)
    assert torch.equal(row["core"], out.flatten(1))
    assert torch.equal(row["state"], layer.kv_cache[1][1])
    original = gdn._sum_squares
    controls = compare_shard(gdn, layer, packed, ba, 2)
    for expected in ("two64", "runtime", "pairwise"):
        control = next(controls)
        assert control["method"] == expected and gdn._sum_squares is original
        assert all(v["variants"] == 1 for v in control["stages"].values())
        assert set(control["norms"]) == {"q", "k", "out"}
    fixed = dict(norm_inputs(row, 9))
    for key, x in fixed.items():
        assert x.shape == (9, 4 if key == "out" else 2, 128)
        assert torch.equal(x[:4], x[5:])
        stats = check_squares(gdn._sum_squares, x, 3)
        assert stats["variants"] == 1 and stats["varying_heads"] == 0
    with pytest.raises(AssertionError):
        check_squares(lambda x: x.square().mean(-1, keepdim=True), fixed["q"], 2)
    with pytest.raises(ValueError, match="one FP32"):
        check_squares(lambda x: x.square().sum(-1), fixed["k"], 2)
    stats = repeat(lambda: stages(gdn, layer, packed, ba), 3)
    assert all(v["variants"] == 1 and v["max_abs"] == 0 for v in stats.values())
    with pytest.raises(ValueError, match="matching TP8"):
        stages(gdn, layer, packed, ba[:4])


def _ref_norm(layer, x, z):
    w = layer.norm.weight.float().reshape(1, 1, -1)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + layer.norm.eps)
    y = y * w
    if layer.norm.activation == "sigmoid":
        return y * torch.sigmoid(z.float())
    return y * F.silu(z.float())


def _reference(layer, x, a, b, z, segments, ref_conv, ref_ssm):
    """Independent sliding-window/recurrent reference over the same segments."""
    hk, hv = layer.head_k_dim, layer.head_v_dim
    ratio = layer.num_v_heads // layer.num_k_heads
    q_dim = layer.num_k_heads * hk
    v_dim = layer.num_v_heads * hv
    keep = W - 1
    weight = layer.conv1d.weight[:, 0, :]
    a_neg = -torch.exp(layer.A_log.float())
    out = torch.zeros(x.shape[0], layer.num_v_heads, hv)
    for start, end, slot, has_initial, _kind in segments:
        t_len = end - start
        hist = ref_conv.get(slot, torch.zeros(keep, QKV_DIM)).clone() if has_initial else torch.zeros(keep, QKV_DIM)
        xin = torch.cat([hist, x[start:end].float()], dim=0)
        y = torch.empty(t_len, QKV_DIM)
        for t in range(t_len):
            acc = torch.zeros(QKV_DIM)
            for j in range(W):
                acc = acc + xin[t + j] * weight[:, j]
            y[t] = acc
        y = F.silu(y)
        ref_conv[slot] = xin[-keep:].clone()

        q, k, v = y.split([q_dim, q_dim, v_dim], dim=-1)
        q = q.reshape(t_len, layer.num_k_heads, hk)
        k = k.reshape(t_len, layer.num_k_heads, hk)
        v = v.reshape(t_len, layer.num_v_heads, hv)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        q = q * (hk**-0.5)
        if ratio != 1:
            q = q.repeat_interleave(ratio, dim=1)
            k = k.repeat_interleave(ratio, dim=1)
        a_s = a[start:end].float() + layer.dt_bias.float()
        g = a_neg * F.softplus(a_s)
        beta = torch.sigmoid(b[start:end].float())
        ssm = ref_ssm.get(slot, torch.zeros(LV, hv, hk)).clone() if has_initial else torch.zeros(LV, hv, hk)
        o = torch.empty(t_len, LV, hv)
        for t in range(t_len):
            ssm = ssm * torch.exp(g[t]).view(LV, 1, 1)
            proj = torch.bmm(ssm, k[t].unsqueeze(-1)).squeeze(-1)
            vhat = (v[t] - proj) * beta[t].unsqueeze(-1)
            ssm = ssm + vhat.unsqueeze(-1) * k[t].unsqueeze(1)
            o[t] = torch.bmm(ssm, q[t].unsqueeze(-1)).squeeze(-1)
        ref_ssm[slot] = ssm
        out[start:end] = _ref_norm(layer, o, z[start:end])
    return out, ref_conv, ref_ssm


def _ref_qkv_gates(layer, y, a_seg, b_seg):
    t_len = len(y)
    ratio = LV // LK
    q, k, v = y.split([LK * HK, LK * HK, LV * HV], dim=-1)

    def norm(x):
        x = x.reshape(t_len, LK, HK).float()
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return x.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(t_len, LV, HK)

    q = norm(q) * (HK**-0.5)
    k = norm(k)
    v = v.reshape(t_len, LV, HV).float()
    decay = torch.exp(-layer.A_log.float().exp() * F.softplus(a_seg.float() + layer.dt_bias.float()))
    beta = torch.sigmoid(b_seg.float())
    return q, k, v, decay, beta


def _ref_ssm_steps(ssm, q, k, v, decay, beta):
    outs, states = [], []
    for t in range(len(v)):
        ssm = ssm * decay[t].view(LV, 1, 1)
        proj = (ssm * k[t][:, None, :]).sum(-1)
        vhat = (v[t] - proj) * beta[t].unsqueeze(-1)
        ssm = ssm + vhat.unsqueeze(-1) * k[t][:, None, :]
        outs.append((ssm * q[t][:, None, :]).sum(-1))
        states.append(ssm.clone())
    return torch.stack(outs), states


def _reference_spec_step(layer, x, a, b, z, rows, ref_conv, ref_ssm):
    """Reference k=1 spec step over gathered spec tokens.

    ``rows`` are ``(start, end, slot0, slot1, accepted)``.  ``ref_conv`` uses
    the wide [W, QKV_DIM] window stored in slot0; ``ref_ssm`` is shared by all
    slots.
    """
    weight = layer.conv1d.weight[:, 0, :]
    out = torch.empty(x.shape[0], LV, HV)
    for start, end, s0, s1, accepted in rows:
        seg = slice(start, end)
        t_len = end - start
        widen = ref_conv.get(s0, torch.zeros(W, QKV_DIM)).clone()
        offset = accepted - 1
        prior = widen[offset : offset + (W - 1)]
        xin = torch.cat([prior, x[seg].float()], dim=0)
        y = torch.empty(t_len, QKV_DIM)
        for t in range(t_len):
            acc = torch.zeros(QKV_DIM)
            for j in range(W):
                acc = acc + xin[t + j] * weight[:, j]
            y[t] = acc
        y = F.silu(y)
        update_len = W - 2 + t_len
        widen[:update_len] = xin[1:]
        ref_conv[s0] = widen
        q, k, v, decay, beta = _ref_qkv_gates(layer, y, a[seg], b[seg])
        ssm = ref_ssm.get((s0, s1)[offset], torch.zeros(LV, HV, HK)).clone()
        raw, states = _ref_ssm_steps(ssm, q, k, v, decay, beta)
        for t, state in enumerate(states):
            ref_ssm[(s0, s1)[t]] = state
        out[seg] = _ref_norm(layer, raw, z[seg])
    return out


def _state_views(layer, ds_conv=False):
    conv = layer.kv_cache[0]
    if ds_conv:
        conv = conv.transpose(-1, -2)
    return conv, layer.kv_cache[1]


@pytest.mark.parametrize("ds_conv", [True, False])
def test_multi_request_segmented_decode_and_slot_reset(gdn, ds_conv):
    torch.manual_seed(19)
    layer = _Layer(seed=3, ds_conv=ds_conv)

    # Seed reference state from the dirty cache so has_initial_state=True rows
    # must continue from it while has_initial_state=False rows must reset it.
    ref_conv_all, ref_ssm = _state_views(layer, ds_conv)
    ref_conv = {slot: ref_conv_all[slot].clone() for slot in range(SLOTS)}
    ref_ssm = {slot: ref_ssm[slot].float().clone() for slot in range(SLOTS)}
    dirty_conv = layer.kv_cache[0].clone()
    dirty_ssm = layer.kv_cache[1].clone()

    # --- Batch 1: two prefills. Slot 2 is reset; slot 1 continues. ---
    x1 = torch.randn(7, QKV_DIM)
    a1 = torch.randn(7, LV)
    b1 = torch.randn(7, LV)
    z1 = torch.randn(7, LV, HV)
    md1 = _md(
        num_prefills=2,
        num_prefill_tokens=7,
        num_actual_tokens=7,
        has_initial_state=torch.tensor([False, True]),
        non_spec_state_indices_tensor=torch.tensor([2, 1]),
        non_spec_query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        prefill_state_indices=torch.tensor([2, 1]),
        prefill_query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False, True]),
    )
    seg1 = [(0, 4, 2, False, "prefill"), (4, 7, 1, True, "prefill")]
    out1 = _run(gdn, layer, md1, x1, b1, a1, z1)
    ref_out1, ref_conv, ref_ssm = _reference(layer, x1, a1, b1, z1, seg1, ref_conv, ref_ssm)
    torch.testing.assert_close(out1, ref_out1, atol=1e-5, rtol=1e-4)

    # Slot 2 reset must not depend on its dirty history.
    fresh = _Layer(seed=3)
    fresh.kv_cache[0][2].zero_()
    fresh.kv_cache[1][2].zero_()
    out_fresh = _run(
        gdn,
        fresh,
        _md(
            num_prefills=1,
            num_prefill_tokens=4,
            num_actual_tokens=4,
            has_initial_state=torch.tensor([False]),
            prefill_query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            prefill_state_indices=torch.tensor([2]),
            prefill_has_initial_state=torch.tensor([False]),
        ),
        x1[:4],
        b1[:4],
        a1[:4],
        z1[:4],
    )
    torch.testing.assert_close(out1[:4], out_fresh, atol=1e-5, rtol=1e-4)

    # --- Batch 2: one decode (slot 1) + one continuation (slot 2) ---
    x2 = torch.randn(3, QKV_DIM)
    a2 = torch.randn(3, LV)
    b2 = torch.randn(3, LV)
    z2 = torch.randn(3, LV, HV)
    md2 = _md(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=1,
        num_decode_tokens=1,
        num_actual_tokens=3,
        has_initial_state=torch.tensor([True, True]),
        non_spec_state_indices_tensor=torch.tensor([1, 2]),
        non_spec_query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
        prefill_state_indices=torch.tensor([2]),
        prefill_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([True]),
    )
    seg2 = [(0, 1, 1, True, "decode"), (1, 3, 2, True, "prefill")]
    out2 = _run(gdn, layer, md2, x2, b2, a2, z2)
    ref_out2, ref_conv, ref_ssm = _reference(layer, x2, a2, b2, z2, seg2, ref_conv, ref_ssm)
    torch.testing.assert_close(out2, ref_out2, atol=1e-5, rtol=1e-4)

    # Decode/continuation must equal a monolithic prefill of the full history.
    # Build the full prompt sequence for slot 1 (3+1 tokens) and slot 2 (4+2).
    # Compare final cache slots against the reference state.
    conv_view, ssm_view = _state_views(layer, ds_conv)
    for slot in (1, 2):
        torch.testing.assert_close(conv_view[slot], ref_conv[slot], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ssm_view[slot], ref_ssm[slot], atol=1e-4, rtol=1e-4)
    # Untouched slots must remain untouched.
    for slot in (0, 3):
        assert torch.equal(layer.kv_cache[0][slot], dirty_conv[slot])
        assert torch.equal(layer.kv_cache[1][slot], dirty_ssm[slot])


def test_continuation_matches_monolithic_and_raw_output(gdn):
    seed = 11
    x = torch.randn(9, QKV_DIM, generator=torch.Generator().manual_seed(seed + 1))
    a = torch.randn(9, LV, generator=torch.Generator().manual_seed(seed + 2))
    b = torch.randn(9, LV, generator=torch.Generator().manual_seed(seed + 3))
    z = torch.randn(9, LV, HV, generator=torch.Generator().manual_seed(seed + 4))

    # Monolithic prefill on slot 1.
    mono = _Layer(seed=seed)
    mono.kv_cache[0].zero_()
    mono.kv_cache[1].zero_()
    out_mono = _run(
        gdn,
        mono,
        _md(
            num_prefills=1,
            num_prefill_tokens=9,
            num_actual_tokens=9,
            has_initial_state=torch.tensor([False]),
            prefill_query_start_loc=torch.tensor([0, 9], dtype=torch.int32),
            prefill_state_indices=torch.tensor([1]),
            prefill_has_initial_state=torch.tensor([False]),
        ),
        x,
        b,
        a,
        z,
    )

    # Chunked: 4 tokens, then 5-token continuation with initial state.
    split = _Layer(seed=seed)
    split.kv_cache[0].zero_()
    split.kv_cache[1].zero_()
    out_a = _run(
        gdn,
        split,
        _md(
            num_prefills=1,
            num_prefill_tokens=4,
            num_actual_tokens=4,
            has_initial_state=torch.tensor([False]),
            prefill_query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            prefill_state_indices=torch.tensor([1]),
            prefill_has_initial_state=torch.tensor([False]),
        ),
        x[:4],
        b[:4],
        a[:4],
        z[:4],
    )
    out_b = _run(
        gdn,
        split,
        _md(
            num_prefills=1,
            num_prefill_tokens=5,
            num_actual_tokens=5,
            has_initial_state=torch.tensor([True]),
            prefill_query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
            prefill_state_indices=torch.tensor([1]),
            prefill_has_initial_state=torch.tensor([True]),
        ),
        x[4:],
        b[4:],
        a[4:],
        z[4:],
    )
    out_chunked = torch.cat([out_a, out_b], dim=0)
    torch.testing.assert_close(out_chunked, out_mono, atol=1e-5, rtol=1e-4)
    for slot_tensor_a, slot_tensor_b in zip(mono.kv_cache, split.kv_cache):
        torch.testing.assert_close(slot_tensor_a[1], slot_tensor_b[1], atol=1e-4, rtol=1e-4)

    # z=None returns the raw recurrent output (no gated RMSNorm).
    raw_mono = _Layer(seed=seed)
    raw_mono.kv_cache[0].zero_()
    raw_mono.kv_cache[1].zero_()
    out_raw = _run(
        gdn,
        raw_mono,
        _md(
            num_prefills=1,
            num_prefill_tokens=9,
            num_actual_tokens=9,
            has_initial_state=torch.tensor([False]),
            prefill_query_start_loc=torch.tensor([0, 9], dtype=torch.int32),
            prefill_state_indices=torch.tensor([1]),
            prefill_has_initial_state=torch.tensor([False]),
        ),
        x,
        b,
        a,
        None,
    )
    assert not torch.allclose(out_raw, out_mono)
    assert torch.isfinite(out_raw).all()


def test_rejects_unsupported_paths(gdn):
    layer = _Layer(seed=5)
    x = torch.randn(2, QKV_DIM)
    a = torch.randn(2, LV)
    b = torch.randn(2, LV)
    base = {
        "num_prefills": 1,
        "num_prefill_tokens": 2,
        "num_actual_tokens": 2,
        "prefill_query_start_loc": torch.tensor([0, 2], dtype=torch.int32),
        "prefill_state_indices": torch.tensor([1]),
        "prefill_has_initial_state": torch.tensor([False]),
    }
    fused = _Layer(seed=5)
    fused.enable_fused_gdn_spec_decode = True
    with pytest.raises(NotImplementedError, match="fused speculative"):
        _run(gdn, fused, _md(**base), x, b, a)
    with pytest.raises(NotImplementedError, match="prefix-cache"):
        _run(gdn, layer, _md(**base, checkpoint=object()), x, b, a)

    rec = _Layer(seed=5)
    rec.use_gdn_recoverssm = True
    with pytest.raises(NotImplementedError, match="RecoverSSM"):
        _run(gdn, rec, _md(**base), x, b, a)

    wide = _Layer(seed=5)
    wide.kv_cache = (
        torch.zeros(SLOTS, W + 1, QKV_DIM),
        wide.kv_cache[1],
    )
    with pytest.raises(NotImplementedError, match="k=1 conv windows"):
        _run(gdn, wide, _md(**base), x, b, a)

    with pytest.raises(ValueError, match="slot"):
        _run(gdn, layer, _md(**{**base, "prefill_state_indices": torch.tensor([0])}), x, b, a)


@pytest.mark.parametrize("ds_conv", [False, True])
def test_spec_k1_two_slots_and_consecutive_accept_reject(gdn, ds_conv):
    torch.manual_seed(31)
    layer = _Layer(seed=21, ds_conv=ds_conv, wide_conv=True, num_spec=1)
    conv_view, ssm_view = _state_views(layer, ds_conv)
    ref_conv = {slot: conv_view[slot].clone() for slot in range(SLOTS)}
    ref_ssm = {slot: ssm_view[slot].float().clone() for slot in range(SLOTS)}
    dirty_conv = layer.kv_cache[0].clone()
    dirty_ssm = layer.kv_cache[1].clone()

    def step(n_rows, accepted, state_slots, seed):
        gen = torch.Generator().manual_seed(seed)
        total = 2 * n_rows
        x = torch.randn(total, QKV_DIM, generator=gen)
        a = torch.randn(total, LV, generator=gen)
        b = torch.randn(total, LV, generator=gen)
        z = torch.randn(total, LV, HV, generator=gen)
        md = _md(
            num_spec_decodes=n_rows,
            num_spec_decode_tokens=total,
            num_actual_tokens=total,
            spec_sequence_masks=torch.ones(n_rows, dtype=torch.bool),
            spec_query_start_loc=torch.arange(0, total + 1, 2, dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor(state_slots, dtype=torch.int32),
            num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
            spec_token_indx=torch.arange(total, dtype=torch.int32),
            non_spec_token_indx=torch.empty(0, dtype=torch.int32),
        )
        out = _run(gdn, layer, md, x, b, a, z)
        rows = [(2 * i, 2 * i + 2, *state_slots[i], accepted[i]) for i in range(n_rows)]
        ref_out = _reference_spec_step(layer, x, a, b, z, rows, ref_conv, ref_ssm)
        torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
        for slot in range(SLOTS):
            torch.testing.assert_close(conv_view[slot], ref_conv[slot], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(ssm_view[slot], ref_ssm[slot], atol=1e-4, rtol=1e-4)

    # Row 0 resumes from slot 1; row 1 resumes from slot 4 after both accepted.
    step(2, [1, 2], [[1, 2], [3, 4]], seed=101)
    # Consecutive step: row 0 now accepts both, row 1 rejects to the first slot.
    step(2, [2, 1], [[1, 2], [3, 4]], seed=102)

    # A single-token spec row (k=1 draft missing on this row) resumes from the
    # second slot and updates only column 0's SSM state; column 1 and the tail
    # of the wide conv window keep their previous values.
    gen = torch.Generator().manual_seed(103)
    x = torch.randn(1, QKV_DIM, generator=gen)
    a = torch.randn(1, LV, generator=gen)
    b = torch.randn(1, LV, generator=gen)
    z = torch.randn(1, LV, HV, generator=gen)
    md = _md(
        num_spec_decodes=1,
        num_spec_decode_tokens=1,
        num_actual_tokens=1,
        spec_sequence_masks=torch.tensor([True]),
        spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[1, 2]], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([2], dtype=torch.int32),
        spec_token_indx=torch.arange(1, dtype=torch.int32),
        non_spec_token_indx=torch.empty(0, dtype=torch.int32),
    )
    out = _run(gdn, layer, md, x, b, a, z)
    ref_out = _reference_spec_step(layer, x, a, b, z, [(0, 1, 1, 2, 2)], ref_conv, ref_ssm)
    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
    for slot in range(SLOTS):
        torch.testing.assert_close(conv_view[slot], ref_conv[slot], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ssm_view[slot], ref_ssm[slot], atol=1e-4, rtol=1e-4)
    for slot in (0, 5, 6, 7):
        assert torch.equal(layer.kv_cache[0][slot], dirty_conv[slot])
        assert torch.equal(layer.kv_cache[1][slot], dirty_ssm[slot])


@pytest.mark.parametrize("ds_conv", [False, True])
def test_spec_k1_mixed_batch_with_wide_non_spec(gdn, ds_conv):
    torch.manual_seed(49)
    layer = _Layer(seed=41, ds_conv=ds_conv, wide_conv=True, num_spec=1)
    conv_wide, ssm_view = _state_views(layer, ds_conv)
    dirty_conv = layer.kv_cache[0].clone()
    dirty_ssm = layer.kv_cache[1].clone()
    ref_conv_wide = {slot: conv_wide[slot].clone() for slot in range(SLOTS)}
    ref_conv_ns = {slot: conv_wide[slot, : W - 1].clone() for slot in range(SLOTS)}
    ref_ssm = {slot: ssm_view[slot].float().clone() for slot in range(SLOTS)}

    gen = torch.Generator().manual_seed(77)
    x = torch.randn(8, QKV_DIM, generator=gen)
    a = torch.randn(8, LV, generator=gen)
    b = torch.randn(8, LV, generator=gen)
    z = torch.randn(8, LV, HV, generator=gen)
    spec_idx = torch.tensor([0, 1, 5, 6], dtype=torch.int32)
    ns_idx = torch.tensor([2, 3, 4, 7], dtype=torch.int32)
    md = _md(
        num_prefills=2,
        num_prefill_tokens=4,
        num_spec_decodes=2,
        num_spec_decode_tokens=4,
        num_actual_tokens=8,
        spec_sequence_masks=torch.tensor([True, False, True, False]),
        spec_query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        spec_state_indices_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([1, 2], dtype=torch.int32),
        spec_token_indx=spec_idx,
        non_spec_token_indx=ns_idx,
        non_spec_query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([5, 6], dtype=torch.int32),
        prefill_query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
        prefill_state_indices=torch.tensor([5, 6], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False, True]),
        has_initial_state=torch.tensor([False, True]),
    )
    out = _run(gdn, layer, md, x, b, a, z)

    x_spec, a_spec, b_spec, z_spec = (t.index_select(0, spec_idx.long()) for t in (x, a, b, z))
    spec_out = _reference_spec_step(
        layer,
        x_spec,
        a_spec,
        b_spec,
        z_spec,
        [(0, 2, 1, 2, 1), (2, 4, 3, 4, 2)],
        ref_conv_wide,
        ref_ssm,
    )
    x_ns, a_ns, b_ns, z_ns = (t.index_select(0, ns_idx.long()) for t in (x, a, b, z))
    ns_out, ref_conv_ns, ref_ssm = _reference(
        layer,
        x_ns,
        a_ns,
        b_ns,
        z_ns,
        [(0, 3, 5, False, "prefill"), (3, 4, 6, True, "prefill")],
        ref_conv_ns,
        ref_ssm,
    )
    expected = torch.full_like(out, float("nan"))
    expected.index_copy_(0, spec_idx.long(), spec_out)
    expected.index_copy_(0, ns_idx.long(), ns_out)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4)

    # Non-spec rows only touch the first width-1 columns of the wide window.
    for slot in (5, 6):
        ref_conv_wide[slot][: W - 1] = ref_conv_ns[slot]
    for slot in range(SLOTS):
        torch.testing.assert_close(conv_wide[slot], ref_conv_wide[slot], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ssm_view[slot], ref_ssm[slot], atol=1e-4, rtol=1e-4)
    # Untouched slots stay dirty; the non-spec reset tail is preserved.
    for slot in (0, 7):
        assert torch.equal(layer.kv_cache[0][slot], dirty_conv[slot])
        assert torch.equal(layer.kv_cache[1][slot], dirty_ssm[slot])
    if ds_conv:
        assert torch.equal(layer.kv_cache[0][5, :, W - 1], dirty_conv[5, :, W - 1])
    else:
        assert torch.equal(layer.kv_cache[0][5, W - 1], dirty_conv[5, W - 1])


def test_neutral_accepted_count_stays_on_non_spec_path(gdn):
    torch.manual_seed(67)
    x = torch.randn(3, QKV_DIM)
    a = torch.randn(3, LV)
    b = torch.randn(3, LV)
    z = torch.randn(3, LV, HV)
    outs = []
    for neutral in (False, True):
        layer = _Layer(seed=61, wide_conv=True, num_spec=1)
        layer.kv_cache[0][2].zero_()
        layer.kv_cache[1][2].zero_()
        md = _md(
            num_prefills=1,
            num_prefill_tokens=3,
            num_actual_tokens=3,
            has_initial_state=torch.tensor([False]),
            prefill_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
            prefill_state_indices=torch.tensor([2]),
            prefill_has_initial_state=torch.tensor([False]),
            num_accepted_tokens=torch.tensor([1]) if neutral else None,
        )
        outs.append(_run(gdn, layer, md, x, b, a, z))
    torch.testing.assert_close(outs[0], outs[1], atol=0, rtol=0)
    assert torch.isfinite(outs[1]).all()


def test_spec_k1_rejects_contaminated_state_and_metadata(gdn):
    layer = _Layer(seed=51, wide_conv=True, num_spec=1)
    gen = torch.Generator().manual_seed(88)
    x = torch.randn(4, QKV_DIM, generator=gen)
    a = torch.randn(4, LV, generator=gen)
    b = torch.randn(4, LV, generator=gen)
    z = torch.randn(4, LV, HV, generator=gen)
    base = {
        "num_spec_decodes": 1,
        "num_spec_decode_tokens": 2,
        "num_actual_tokens": 2,
        "spec_sequence_masks": torch.tensor([True]),
        "spec_query_start_loc": torch.tensor([0, 2], dtype=torch.int32),
        "spec_state_indices_tensor": torch.tensor([[1, 2]], dtype=torch.int32),
        "num_accepted_tokens": torch.tensor([1], dtype=torch.int32),
        "spec_token_indx": torch.arange(2, dtype=torch.int32),
        "non_spec_token_indx": torch.empty(0, dtype=torch.int32),
    }
    snapshot = (layer.kv_cache[0].clone(), layer.kv_cache[1].clone())

    def expect(md, match):
        with pytest.raises((ValueError, NotImplementedError), match=match):
            _run(
                gdn,
                layer,
                md,
                x[: md.num_actual_tokens],
                b[: md.num_actual_tokens],
                a[: md.num_actual_tokens],
                z[: md.num_actual_tokens],
            )
        assert torch.equal(layer.kv_cache[0], snapshot[0])
        assert torch.equal(layer.kv_cache[1], snapshot[1])

    expect(_md(**{**base, "spec_state_indices_tensor": torch.tensor([[2, 2]])}), "reused")
    expect(_md(**{**base, "spec_state_indices_tensor": torch.tensor([[0, 2]])}), "invalid")
    expect(_md(**{**base, "num_accepted_tokens": torch.tensor([3])}), "accepted|k=1")
    expect(_md(**{**base, "num_actual_tokens": 3}), "cover num_actual_tokens")
    expect(_md(**{**base, "num_spec_decode_tokens": 1}), "token range")
    for other_row in (0, -1, 3):
        mixed = {
            **base,
            "num_actual_tokens": 3,
            "num_decodes": 1,
            "num_decode_tokens": 1,
            "non_spec_query_start_loc": torch.tensor([0, 1]),
            "non_spec_state_indices_tensor": torch.tensor([3]),
            "non_spec_token_indx": torch.tensor([other_row]),
        }
        expect(_md(**mixed), "partition")
    expect(
        _md(
            **{
                **base,
                "num_spec_decode_tokens": 3,
                "num_actual_tokens": 3,
                "spec_query_start_loc": torch.tensor([0, 3], dtype=torch.int32),
                "spec_token_indx": torch.arange(3, dtype=torch.int32),
            }
        ),
        "k=1|2 tokens",
    )
    expect(
        _md(
            **{
                **base,
                "num_spec_decodes": 2,
                "num_spec_decode_tokens": 4,
                "num_actual_tokens": 4,
                "spec_sequence_masks": torch.tensor([True, True]),
                "spec_query_start_loc": torch.tensor([0, 2, 4], dtype=torch.int32),
                "spec_state_indices_tensor": torch.tensor([[1, 2], [1, 3]], dtype=torch.int32),
                "num_accepted_tokens": torch.tensor([1, 1], dtype=torch.int32),
                "spec_token_indx": torch.arange(4, dtype=torch.int32),
            }
        ),
        "reused",
    )
    expect(
        _md(**{**base, "spec_state_indices_tensor": torch.tensor([[1, 2, 3]], dtype=torch.int32)}),
        "k=1",
    )
    expect(
        _md(
            **{
                **base,
                "num_prefills": 1,
                "num_prefill_tokens": 1,
                "num_actual_tokens": 3,
                "spec_token_indx": torch.tensor([0, 1], dtype=torch.int32),
                "non_spec_token_indx": torch.tensor([2], dtype=torch.int32),
                "non_spec_query_start_loc": torch.tensor([0, 1], dtype=torch.int32),
                "non_spec_state_indices_tensor": torch.tensor([1], dtype=torch.int32),
                "prefill_query_start_loc": torch.tensor([0, 1], dtype=torch.int32),
                "prefill_state_indices": torch.tensor([1], dtype=torch.int32),
                "prefill_has_initial_state": torch.tensor([True]),
                "has_initial_state": torch.tensor([True]),
            }
        ),
        "reused",
    )
    narrow = _Layer(seed=51, wide_conv=False, num_spec=1)
    with pytest.raises(NotImplementedError, match="wide conv window"):
        _run(gdn, narrow, _md(**base), x[:2], b[:2], a[:2], z[:2])
