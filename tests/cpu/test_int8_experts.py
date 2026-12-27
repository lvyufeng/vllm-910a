"""Check CPU INT8 routed-expert packing without a device or native library."""

from types import SimpleNamespace as NS

import pytest
import torch

from tools import int8_experts_910a as experts


def _ref_quant(rows):
    """Independent per-output-row quantization using the head convention."""
    values = rows.float()
    absmax = values.abs().amax(-1)
    scale = absmax.clamp_min(1e-8) / 127
    quantized = (values / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale.half()


def _reference(w13, w2):
    """Build the expected tiles with explicit row/tile indices, not reshapes."""
    experts_count, two_i, hidden = w13.shape
    intermediate = two_i // 2
    q13, s13 = _ref_quant(w13)
    q2, s2 = _ref_quant(w2)
    groups_gu, blocks_h = intermediate // 16, hidden // 32
    groups_dn, blocks_i = hidden // 256, intermediate // 32
    gate_up = torch.empty((experts_count, groups_gu, blocks_h, 2, 16, 32), dtype=torch.int8)
    gate_up_scales = torch.empty((experts_count, groups_gu, 32), dtype=torch.float16)
    down = torch.empty((experts_count, groups_dn, blocks_i, 16, 16, 32), dtype=torch.int8)
    for e in range(experts_count):
        for g in range(groups_gu):
            for part in range(2):
                for n in range(16):
                    row = part * intermediate + g * 16 + n
                    gate_up[e, g, :, part, n, :] = q13[e, row].reshape(blocks_h, 32)
            gate_up_scales[e, g, :16] = s13[e, g * 16 : (g + 1) * 16]
            gate_up_scales[e, g, 16:] = s13[e, intermediate + g * 16 : intermediate + (g + 1) * 16]
        for h in range(hidden):
            group, offset = divmod(h, 256)
            n0, n1 = divmod(offset, 16)
            down[e, group, :, n0, n1, :] = q2[e, h].reshape(blocks_i, 32)
    return gate_up, gate_up_scales, down, s2


def _small_weights(intermediate=64, hidden=256, count=2, seed=7):
    generator = torch.Generator().manual_seed(seed)
    w13 = (torch.randn(count, 2 * intermediate, hidden, generator=generator) * 0.05).half()
    w2 = (torch.randn(count, hidden, intermediate, generator=generator) * 0.05).half()
    return w13, w2


def _assert_contiguous_cpu(result):
    for tensor in result:
        assert tensor.device.type == "cpu" and tensor.is_contiguous()


@pytest.mark.parametrize("intermediate,chunk_rows", [(64, 48), (128, 48), (64, 1024)])
def test_pack_layout_interleave_down_tail_and_scales(intermediate, chunk_rows):
    hidden, count = 256, 2
    w13, w2 = _small_weights(intermediate, hidden, count)
    w13[0, 0].zero_()  # zero row keeps scale 0
    w13[0, 1].zero_()
    w13[0, 1, 0] = -127
    w13[0, 1, 1] = 127  # exact integer row has scale 1
    w2[1, 0].zero_()
    before = (w13.clone(), w2.clone())

    result = experts._pack_small(w13, w2, chunk_rows=chunk_rows)
    _assert_contiguous_cpu(result)
    gate_up, gate_up_scales, down, down_scales = result
    assert gate_up.dtype == torch.int8 and gate_up.shape == (count, intermediate // 16, hidden // 32, 2, 16, 32)
    assert gate_up_scales.dtype == torch.float16 and gate_up_scales.shape == (count, intermediate // 16, 32)
    assert down.dtype == torch.int8 and down.shape == (count, hidden // 256, intermediate // 32, 16, 16, 32)
    assert down_scales.dtype == torch.float16 and down_scales.shape == (count, hidden)

    expected = _reference(w13, w2)
    for got, want in zip(result, expected):
        assert torch.equal(got, want)
    assert gate_up_scales[0, 0, 0] == 0
    assert gate_up_scales[0, 0, 1] == 1
    assert down_scales[1, 0] == 0
    assert torch.equal(w13, before[0]) and torch.equal(w2, before[1])

    # A different chunking reuses the same tails and must be bit-identical.
    full = experts._pack_small(w13, w2, chunk_rows=1024)
    for got, want in zip(result, full):
        assert torch.equal(got, want)


def test_pack_accepts_non_contiguous_weights():
    w13, w2 = _small_weights()
    padded13 = torch.cat([w13, w13], dim=-1)
    padded2 = torch.cat([w2, w2], dim=-1)
    expected = experts._pack_small(w13, w2, chunk_rows=48)
    result = experts._pack_small(padded13[..., : w13.shape[-1]], padded2[..., : w2.shape[-1]], chunk_rows=48)
    for got, want in zip(result, expected):
        assert torch.equal(got, want)


def test_worker_default_device_and_cross_group_chunks():
    w13, w2 = _small_weights(128, 768)
    with torch.device("meta"):
        result = experts._pack_small(w13, w2, chunk_rows=304)
    _assert_contiguous_cpu(result)
    for got, want in zip(result, _reference(w13, w2)):
        assert torch.equal(got, want)


def test_pack_real_qwen4_shard():
    count, intermediate, hidden = 256, 64, 2048
    w13 = torch.zeros(count, 2 * intermediate, hidden, dtype=torch.float16)
    w2 = torch.zeros(count, hidden, intermediate, dtype=torch.float16)
    generator = torch.Generator().manual_seed(13)
    rows = [(0, 0), (0, 1), (0, intermediate + 3), (127, 5), (127, intermediate + 7), (255, 2 * intermediate - 1)]
    for e, row in rows:
        w13[e, row] = (torch.randn(hidden, generator=generator) * 0.05).half()
    down_rows = [(0, 0), (1, 255), (128, 1024), (255, 2047)]
    for e, h in down_rows:
        w2[e, h] = (torch.randn(intermediate, generator=generator) * 0.05).half()
    before = (w13.clone(), w2.clone())

    result = experts.pack_experts(w13, w2)
    _assert_contiguous_cpu(result)
    gate_up, gate_up_scales, down, down_scales = result
    assert gate_up.shape == (count, intermediate // 16, hidden // 32, 2, 16, 32)
    assert gate_up_scales.shape == (count, intermediate // 16, 32)
    assert down.shape == (count, hidden // 256, intermediate // 32, 16, 16, 32)
    assert down_scales.shape == (count, hidden)

    for e, row in rows:
        values = w13[e, row].float()
        scale = values.abs().max().clamp_min(1e-8) / 127
        quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
        part, local = divmod(row, intermediate)
        group, n = divmod(local, 16)
        assert torch.equal(gate_up[e, group, :, part, n, :], quantized.reshape(hidden // 32, 32))
        assert gate_up_scales[e, group, 16 * part + n] == scale.half()
    for e, h in down_rows:
        values = w2[e, h].float()
        scale = values.abs().max().clamp_min(1e-8) / 127
        quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
        group, offset = divmod(h, 256)
        n0, n1 = divmod(offset, 16)
        assert torch.equal(down[e, group, :, n0, n1, :], quantized.reshape(intermediate // 32, 32))
        assert down_scales[e, h] == scale.half()

    for tensor in (gate_up[2], gate_up_scales[2], down[2], down_scales[2]):
        assert not tensor.any()
    assert torch.equal(w13, before[0]) and torch.equal(w2, before[1])


@pytest.mark.parametrize(
    "shape13,shape2",
    [
        ((0, 128, 256), (0, 256, 64)),  # no experts
        ((257, 128, 256), (257, 256, 64)),  # too many experts
        ((2, 192, 256), (2, 256, 96)),  # intermediate not TP4/8
        ((2, 129, 256), (2, 256, 64)),  # odd gate/up width
        ((2, 128, 128), (2, 128, 64)),  # hidden not a 256 multiple
        ((1, 128, 2304), (1, 2304, 64)),  # hidden above 2048
        ((2, 128, 256), (2, 256, 32)),  # mismatched weight shapes
        ((2, 128), (2, 256, 64)),  # wrong rank
    ],
)
def test_reject_invalid_small_geometry(shape13, shape2):
    w13 = torch.zeros(shape13, dtype=torch.float16)
    w2 = torch.zeros(shape2, dtype=torch.float16)
    with pytest.raises(ValueError, match="expert"):
        experts._pack_small(w13, w2)


def test_public_requires_real_qwen4_geometry():
    w13, w2 = _small_weights()
    with pytest.raises(ValueError, match="Qwen4 local expert shape"):
        experts.pack_experts(w13, w2)
    w13 = torch.zeros(256, 128, 256, dtype=torch.float16)
    w2 = torch.zeros(256, 256, 64, dtype=torch.float16)
    with pytest.raises(ValueError, match="Qwen4 local expert shape"):
        experts.pack_experts(w13, w2)


def test_reject_bad_chunk_rows():
    w13, w2 = _small_weights()
    for invalid in (0, 8, 15, 17, -16, 16.0):
        with pytest.raises(ValueError, match="chunk_rows"):
            experts._pack_small(w13, w2, chunk_rows=invalid)


def test_reject_wrong_device_and_dtype():
    w13, w2 = _small_weights()
    meta13 = torch.empty(w13.shape, dtype=torch.float16, device="meta")
    meta2 = torch.empty(w2.shape, dtype=torch.float16, device="meta")
    for left, right in ((meta13, w2), (w13, meta2)):
        with pytest.raises(ValueError, match="CPU FP16"):
            experts._pack_small(left, right)
    for dtype in (torch.float32, torch.int8):
        with pytest.raises(ValueError, match="CPU FP16"):
            experts._pack_small(w13.to(dtype), w2)
        with pytest.raises(ValueError, match="CPU FP16"):
            experts._pack_small(w13, w2.to(dtype))


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("target", ["gate_up", "down", "tail"])
def test_reject_non_finite_weights(value, target):
    w13, w2 = _small_weights()
    if target == "gate_up":
        w13[1, 100, 10] = value
    elif target == "down":
        w2[0, 200, 20] = value
    else:
        w2[1, 255, 63] = value  # last row of a tail chunk
    with pytest.raises(ValueError, match="non-finite"):
        experts._pack_small(w13, w2, chunk_rows=48)


@pytest.mark.parametrize("target", ["gate_up", "down"])
def test_reject_scale_underflow_but_allow_zero_rows(target):
    w13, w2 = _small_weights()
    tiny = torch.tensor(1e-6, dtype=torch.float16)
    assert tiny > 0 and tiny.half() / 127 == 0
    if target == "gate_up":
        w13[1, 100].fill_(tiny)
    else:
        w2[0, 200].fill_(tiny)
    with pytest.raises(ValueError, match="underflow"):
        experts._pack_small(w13, w2)
    zero13 = torch.zeros_like(w13)
    zero2 = torch.zeros_like(w2)
    result = experts._pack_small(zero13, zero2, chunk_rows=48)
    for tensor in result:
        assert not tensor.any()


def test_route_checks_happen_before_narrowing():
    x = torch.zeros(2, 2048, dtype=torch.float16)
    weights = torch.ones(2, 8) / 8
    ids = torch.arange(16).view(2, 8)
    ids[0, -1] = 255
    experts._check_routes(x, weights, ids, x.device)
    experts._check_routes(x[:0], weights[:0], ids[:0], x.device)
    for invalid in (-1, 256, 2**32):
        bad = ids.clone()
        bad[1, 0] = invalid
        with pytest.raises(ValueError, match="expert ID outside"):
            experts._check_routes(x, weights, bad, x.device)
    for invalid in (float("nan"), 100000.0):
        bad = weights.clone()
        bad[0, 1] = invalid
        with pytest.raises(ValueError, match="non-finite"):
            experts._check_routes(x, bad, ids, x.device)
    for args in ((x.float(), weights, ids), (x, weights, ids.float()), (x, weights[:, :7], ids)):
        with pytest.raises(ValueError):
            experts._check_routes(*args, x.device)


def test_expert_abi_and_short_tail():
    # Replace CANN only; run the real parameter construction and address order.
    op = experts.Int8Experts.__new__(experts.Int8Experts)
    args = [torch.zeros(1) for _ in range(13)]
    x, ids, weights, *buffers = args
    op.packed = buffers[:4]
    op.xz, op.sx, op.act, op.az, op.sa, out = buffers[4:]
    calls = []
    op.stream = NS(synchronize=lambda: calls.append("sync"), npu_stream=100)
    op.lib = NS(moe_run=lambda *values: calls.append(values))
    op.width, op.params, op.device = 128, {}, torch.device("cpu")
    op._chunk(x, ids, weights, out)
    assert [p.tolist() for p in op.params[1]] == [
        [1, 2048],
        [1, 8, 128, 2048, 8, 4],
        [8, 128],
        [1, 8, 128, 2048, 0],
    ]
    assert calls == ["sync", (1, 128, *(t.data_ptr() for t in args + list(op.params[1])), 100)]
    op.lib.moe_run = lambda *a: 100
    with pytest.raises(RuntimeError, match="launch failed"):
        op._chunk(x, ids, weights, out)


@pytest.mark.parametrize("paired", [True, False])
def test_paired_dispatch_preserves_routing_and_returns_int8(paired):
    x = torch.tensor([[1, 0], [0, 0]], dtype=torch.float16)
    weights, ids = torch.ones(2, 8), torch.arange(16).view(2, 8)
    observed = []

    def reference(layer, hidden, w, indices, shared, shared_input):
        assert hidden is x and w is weights and indices is ids
        observed.append(layer)
        return NS(routed_out=hidden)

    def project(hidden, w, indices):
        assert hidden is x and w is weights and indices is ids
        return hidden * 2

    owner = NS(quant_method=NS(apply=reference))
    call = experts._RoutedCall(owner, project, NS, paired)
    result = call(owner, x, weights, ids, None, None)
    assert torch.equal(result.routed_out, x * 2) and result.expert_tokens is None
    assert observed == ([owner] if paired else []) and call.rows == 2
    assert call.max_abs == float(paired) and call.min_cosine == 1
    with pytest.raises(RuntimeError, match="contribution"):
        call(owner, x, weights, ids, NS(), None)
    with pytest.raises(RuntimeError, match="contribution"):
        call(NS(), x, weights, ids, None, None)
    owner._ascend_moe_lora_context = True
    with pytest.raises(RuntimeError, match="LoRA"):
        call(owner, x, weights, ids, None, None)


def test_layer_contract_requires_local_tp8_and_a_free_instance():
    class Method:
        pass

    owner = NS(
        moe_config=NS(num_experts=256, has_bias=False),
        router=NS(eplb_state=None),
        quant_method=Method(),
        use_ep=False,
        apply_router_weight_on_input=False,
        activation="silu",
        w13_weight=torch.empty(256, 128, 2048, dtype=torch.float16, device="meta"),
        w2_weight=torch.empty(256, 2048, 64, dtype=torch.float16, device="meta"),
    )
    experts._check_layer(owner, Method)
    for key, value in (("use_ep", True), ("activation", "gelu"), ("mix_placement", True)):
        with pytest.raises(ValueError, match="TP-only"):
            experts._check_layer(NS(**{**vars(owner), key: value}), Method)
    owner.w2_weight = owner.w2_weight.float()
    with pytest.raises(ValueError, match="TP8 FP16"):
        experts._check_layer(owner, Method)
    owner.quant_method.apply = lambda: None
    with pytest.raises(ValueError, match="unmodified"):
        experts._check_layer(owner, Method)
