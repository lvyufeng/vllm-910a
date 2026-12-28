"""CPU tests for the 910A k=1 MTP greedy sampling hooks."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from helpers import load_overlay

spec = load_overlay("worker/v2/sample/spec_910a.py")


def _prepare_case():
    target_ids = torch.arange(100, 108, dtype=torch.int32)
    target_positions = torch.tensor([5, 6, 7, 10, 11, 12, 20, 21], dtype=torch.int32)
    target = SimpleNamespace(
        num_reqs=3,
        input_ids=target_ids,
        positions=target_positions,
        query_start_loc=torch.tensor([0, 3, 6, 8], dtype=torch.int32),
        seq_lens=torch.tensor([10, 20, 30], dtype=torch.int32),
        idx_mapping=torch.tensor([2, 0, 1], dtype=torch.int32),
    )
    buffers = SimpleNamespace(
        input_ids=torch.full((8,), -7, dtype=torch.int32),
        positions=torch.full((8,), -3, dtype=torch.int32),
        query_start_loc=torch.full((6,), -9, dtype=torch.int32),
        seq_lens=torch.full((5,), -9, dtype=torch.int32),
    )
    last_token_indices = torch.full((5,), -1, dtype=torch.int64)
    current_draft_step = torch.tensor([7], dtype=torch.int64)
    num_sampled = torch.tensor([2, 0, 3], dtype=torch.int32)
    num_rejected = torch.tensor([1, 0, 0], dtype=torch.int32)
    last_sampled = torch.tensor([[22], [33], [44], [0], [0]], dtype=torch.int64)
    next_prefill_tokens = torch.tensor([[55, 66, 77, 0, 0]], dtype=torch.int32)
    return (
        target,
        buffers,
        last_token_indices,
        current_draft_step,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
    )


def test_draft_prefill_inputs_chunk_rejection_and_padding():
    (
        target,
        buffers,
        last_token_indices,
        current_draft_step,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
    ) = _prepare_case()

    spec.prepare_prefill_inputs(
        last_token_indices,
        current_draft_step,
        buffers,
        target,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        5,
    )

    # Request 0: query [0,3), one rejected token -> live length 2.
    # Request 1: chunked prefill [3,6), next token from next_prefill_tokens.
    # Request 2: decode [6,8), next token from last_sampled[1].
    assert buffers.input_ids.tolist() == [101, 44, -7, 104, 105, 55, 107, 33]
    assert buffers.positions.tolist() == [5, 6, -3, 10, 11, 12, 20, 21]
    assert last_token_indices.tolist() == [1, 5, 7, 0, 0]
    assert buffers.query_start_loc.tolist() == [0, 3, 6, 8, 8, 8]
    assert buffers.seq_lens.tolist() == [10, 20, 30, 0, 0]
    assert current_draft_step.item() == 0
    # Target inputs were only read, never modified.
    assert target.input_ids.tolist() == list(range(100, 108))
    assert target.positions.tolist() == [5, 6, 7, 10, 11, 12, 20, 21]


def test_draft_prefill_inputs_accepts_flat_last_sampled_and_masked_row():
    target = SimpleNamespace(
        num_reqs=2,
        input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        positions=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([2, 4], dtype=torch.int32),
        idx_mapping=torch.tensor([-1, 1], dtype=torch.int32),
    )
    buffers = SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int32),
        positions=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        seq_lens=torch.zeros(2, dtype=torch.int32),
    )
    last_token_indices = torch.zeros(2, dtype=torch.int64)
    step = torch.tensor(3, dtype=torch.int64)
    spec.prepare_prefill_inputs(
        last_token_indices,
        step,
        buffers,
        target,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([9, 8], dtype=torch.int32),  # flat shape accepted
        torch.tensor([[7, 6]], dtype=torch.int32),
        2,
    )
    # Row 0 is masked (idx -1): only qsl/seq are updated.
    assert buffers.input_ids[:2].tolist() == [0, 0]
    assert buffers.positions[:2].tolist() == [0, 0]
    assert last_token_indices[0].item() == 0
    # Row 1 decodes using last_sampled[1] == 8.
    assert buffers.input_ids[2:].tolist() == [4, 8]
    assert buffers.positions[2:].tolist() == [2, 3]
    assert last_token_indices[1].item() == 3
    assert buffers.query_start_loc.tolist() == [0, 2, 4]
    assert buffers.seq_lens.tolist() == [2, 4]
    assert step.item() == 0


def test_gather_draft_sampled_placeholders_boundary_and_empty():
    input_ids = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3, 20, 21, 22, 23], dtype=torch.int32)
    logits_indices = torch.tensor([1, 2, 3, 5, 6, 7], dtype=torch.int64)
    expanded_idx_mapping = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32)
    expanded_local_pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    prefill_len = torch.tensor([2, 5], dtype=torch.int32)

    draft, pos = spec.gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
    )
    # Row 0 starts at local_pos 0 -> never a placeholder.  Rows 1/2 have
    # pos-local_pos=1 < prefill_len[0]=2 -> placeholders.  Request 1 already
    # sampled past prefill_len=5, so its rows stay real.
    assert draft.tolist() == [11, -1, -1, 15, 16, 17]
    assert draft.dtype == input_ids.dtype
    assert pos.tolist() == [1, 2, 3, 21, 22, 23]

    # The comparison is strict: pos-local_pos == prefill_len is not a placeholder.
    draft2, _ = spec.gather_draft_sampled(
        input_ids,
        positions,
        torch.tensor([3, 7]),
        torch.tensor([0, 1]),
        torch.tensor([1, 1]),
        torch.tensor([2, 22]),
    )
    assert draft2.tolist() == [13, 17]

    empty_draft, empty_pos = spec.gather_draft_sampled(
        input_ids,
        positions,
        torch.empty(0, dtype=torch.int64),
        expanded_idx_mapping[:0],
        expanded_local_pos[:0],
        prefill_len,
    )
    assert empty_draft.numel() == 0 and empty_pos.numel() == 0
    assert empty_draft.dtype == input_ids.dtype and empty_pos.dtype == positions.dtype


def test_flatten_sampled_vectorized_and_noncontiguous():
    flat = torch.full((11,), 99, dtype=torch.int64)
    sampled = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]], dtype=torch.int64)
    cu = torch.tensor([0, 2, 4, 6, 7, 9, 11], dtype=torch.int32)
    counts = torch.tensor([2, 1, 0, 1, 1, 2], dtype=torch.int32)
    out = spec.flatten_sampled(flat, sampled, sampled.stride(0), counts, cu)
    assert out is flat
    assert flat.tolist() == [0, 1, 2, 99, 99, 99, 6, 8, 99, 10, 11]

    base = torch.arange(24, dtype=torch.int64).view(6, 4)
    strided = base[:, 1::2]  # [num_reqs, 2], first-column stride is 4
    flat2 = torch.full((11,), -1, dtype=torch.int64)
    spec.flatten_sampled(flat2, strided, strided.stride(0), counts, cu)
    assert flat2.tolist() == [1, 3, 5, -1, -1, -1, 13, 17, -1, 21, 23]

    # The patch installs this object as the Triton kernel; the launcher must
    # accept the kernel call form and ignore launch-only kwargs.
    flat3 = torch.full((11,), -1, dtype=torch.int64)
    spec.flatten_sampled_kernel[(6,)](flat3, sampled, sampled.stride(0), counts, cu, num_warps=1)
    assert flat3.tolist() == [0, 1, 2, -1, -1, -1, 6, 8, -1, 10, 11]

    with pytest.raises(ValueError, match="invalid sampled count"):
        spec.flatten_sampled(
            torch.zeros(2, dtype=torch.int64),
            torch.zeros((1, 2), dtype=torch.int64),
            2,
            torch.tensor([3]),
            torch.tensor([0, 2]),
        )


def _greedy_batch():
    # Requests: accept, reject, single row (chunked prefill), placeholder
    # reject, tie reject, NaN row accepted.
    logits = torch.zeros(11, 10)

    def max_at(row, token, value=10.0):
        logits[row, token] = value

    max_at(0, 3)
    max_at(1, 5)
    max_at(2, 2)
    max_at(3, 7)
    max_at(4, 4)
    max_at(5, 6)
    max_at(6, 9)
    max_at(7, 2)
    max_at(7, 5)
    max_at(8, 8)
    logits[9, 4] = 9.0
    logits[9, 1] = float("nan")  # NaN must be treated as -inf
    max_at(10, 8)

    draft = torch.tensor(
        [0, 3, 0, 1, 0, 0, -1, 0, 5, 0, 4],
        dtype=torch.int32,
    )
    cu = torch.tensor([0, 2, 4, 5, 7, 9, 11], dtype=torch.int32)
    idx = torch.tensor([2, 0, 1, 5, 7, 9], dtype=torch.int32)
    exp_idx = torch.tensor([2, 2, 0, 0, 1, 5, 5, 7, 7, 9, 9], dtype=torch.int32)
    local = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    pos = torch.arange(100, 111, dtype=torch.int32)
    temp = torch.zeros(10)
    seed = torch.arange(10)
    return logits, draft, cu, pos, idx, exp_idx, local, temp, seed


def test_greedy_rejection_accept_reject_chunk_placeholder_tie_nan():
    logits, draft, cu, pos, idx, exp_idx, local, temp, seed = _greedy_batch()
    sampled, num_sampled = spec.rejection_sample(logits, None, draft, cu, pos, idx, exp_idx, local, temp, seed, 1)
    assert sampled.dtype == torch.int64 and num_sampled.dtype == torch.int32
    assert sampled.shape == (6, 2) and num_sampled.shape == (6,)
    # Accepted request: sampled draft + bonus target argmax.
    assert sampled[0].tolist() == [3, 5] and num_sampled[0].item() == 2
    # Rejected request: target argmax wins.
    assert sampled[1].tolist() == [2, 0] and num_sampled[1].item() == 1
    # Single-row request (no draft slot) always produces one bonus token.
    assert sampled[2].tolist() == [4, 0] and num_sampled[2].item() == 1
    # -1 placeholder draft is rejected and cannot be accepted.
    assert sampled[3].tolist() == [6, 0] and num_sampled[3].item() == 1
    # Tie resolves to the first index, so draft token 5 is rejected.
    assert sampled[4].tolist() == [2, 0] and num_sampled[4].item() == 1
    # NaN logits are treated as -inf; draft token 4 matches the real max.
    assert sampled[5].tolist() == [4, 8] and num_sampled[5].item() == 2
    num_rejected = (cu[1:] - cu[:-1]) - num_sampled.to(torch.int32)
    assert num_rejected.tolist() == [0, 1, 0, 1, 1, 0]


def test_greedy_draft_temperature_uses_only_active_request_slots():
    logits, draft, cu, pos, idx, exp_idx, local, temp, seed = _greedy_batch()
    args = (logits, None, draft, cu, pos, idx, exp_idx, local, temp, seed, 1)
    expected = spec.rejection_sample(*args)
    separate = torch.ones_like(temp)
    separate[idx.long()] = 0.0
    for buf in (temp, separate):
        result = spec.rejection_sample(*args, draft_temperature=buf)
        assert all(torch.equal(x, y) for x, y in zip(result, expected, strict=True))
    separate[9] = 0.25
    with pytest.raises(NotImplementedError, match="greedy drafting"):
        spec.rejection_sample(*args, draft_temperature=separate)
    with pytest.raises(ValueError, match="same shape"):
        spec.rejection_sample(*args, draft_temperature=temp[:-1])


def test_greedy_rejection_empty_batch():
    logits = torch.empty((0, 10))
    draft = torch.empty(0, dtype=torch.int32)
    cu = torch.tensor([0], dtype=torch.int32)
    pos = torch.empty(0, dtype=torch.int32)
    idx = torch.empty(0, dtype=torch.int32)
    exp_idx = torch.empty(0, dtype=torch.int32)
    local = torch.empty(0, dtype=torch.int32)
    sampled, num_sampled = spec.rejection_sample(
        logits,
        None,
        draft,
        cu,
        pos,
        idx,
        exp_idx,
        local,
        torch.zeros(0),
        torch.zeros(0),
        1,
    )
    assert sampled.shape == (0, 2) and sampled.dtype == torch.int64
    assert num_sampled.shape == (0,) and num_sampled.dtype == torch.int32


def test_rejection_rejects_unsupported_modes():
    logits, draft, cu, pos, idx, exp_idx, local, temp, seed = _greedy_batch()
    kwargs = {
        "target_logits": logits,
        "draft_logits_cache": None,
        "draft_sampled": draft,
        "cu_num_logits": cu,
        "pos": pos,
        "idx_mapping": idx,
        "expanded_idx_mapping": exp_idx,
        "expanded_local_pos": local,
        "temperature": temp,
        "seed": seed,
        "num_speculative_steps": 1,
    }

    with pytest.raises(NotImplementedError, match="only k=1"):
        spec.rejection_sample(**{**kwargs, "num_speculative_steps": 2})
    with pytest.raises(NotImplementedError, match="greedy drafting"):
        spec.rejection_sample(**{**kwargs, "draft_logits_cache": object()})
    with pytest.raises(NotImplementedError, match="greedy target"):
        spec.rejection_sample(**{**kwargs, "temperature": torch.zeros(10).index_fill_(0, torch.tensor([2]), 0.7)})
    with pytest.raises(NotImplementedError, match="greedy target"):
        spec.rejection_sample(**{**kwargs, "temperature": torch.zeros(10).index_fill_(0, torch.tensor([1]), -0.1)})
    with pytest.raises(NotImplementedError, match="only greedy target"):
        spec.rejection_sample(**{**kwargs, "use_fp64": True})
    with pytest.raises(NotImplementedError, match="synthetic"):
        spec.rejection_sample(**{**kwargs, "synthetic_conditional_rates": torch.ones(1)})
    with pytest.raises(NotImplementedError, match="block verification"):
        spec.rejection_sample(**{**kwargs, "use_block_verification": True})
    with pytest.raises(NotImplementedError, match="FLy"):
        spec.rejection_sample(**{**kwargs, "fly_window_size": 1})
    for name, value in (
        ("contexts", torch.zeros(11, 1, dtype=torch.int32)),
        ("watermarking", torch.zeros(6, dtype=torch.bool)),
        ("watermarking_skip_mask", torch.zeros(11, dtype=torch.bool)),
        ("watermark_key", 123),
    ):
        with pytest.raises(NotImplementedError, match="watermark"):
            spec.rejection_sample(**{**kwargs, name: value})
    bad_cu = torch.tensor([0, 3, 11], dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="at most one draft row"):
        spec.rejection_sample(**{**kwargs, "cu_num_logits": bad_cu})


def _stub(monkeypatch, name, *, package=False, **attrs):
    module = types.ModuleType(name)
    if package:
        module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    if "." in name:
        parent_name, child = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None and not hasattr(parent, child):
            setattr(parent, child, module)
    return module


def test_patch_binds_spec_hooks_and_ctor_contract(monkeypatch):
    # Minimal vLLM module tree so patch_910a can be imported without the wheel.
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.mm",
        "vllm.v1.worker.gpu.sample",
        "vllm.v1.worker.gpu.spec_decode",
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar",
        "vllm_ascend",
        "vllm_ascend.worker",
        "vllm_ascend.worker.v2",
        "vllm_ascend.worker.v2.sample",
    ):
        _stub(monkeypatch, name, package=True)

    _stub(monkeypatch, "vllm.v1.attention.ops", package=True)
    _stub(monkeypatch, "vllm.v1.attention.ops.metadata")
    _stub(
        monkeypatch,
        "vllm.v1.worker.gpu.buffer_utils",
        StagedWriteTensor=type("StagedWriteTensor", (), {}),
        FusedStagedWriter=type("FusedStagedWriter", (), {}),
    )
    _stub(monkeypatch, "vllm.v1.worker.gpu.input_batch")
    _stub(monkeypatch, "vllm.v1.worker.gpu.model_runner")
    _stub(monkeypatch, "vllm.v1.worker.gpu.mm.rope", RopeState=type("RopeState", (), {}))

    sample_names = (
        "bad_words",
        "gumbel",
        "logit_bias",
        "logprob",
        "min_p",
        "penalties",
        "sampler",
        "states",
    )
    sample_modules = {name: _stub(monkeypatch, f"vllm.v1.worker.gpu.sample.{name}") for name in sample_names}

    calls = []

    class _RejectionSampler:
        def __init__(self, sampler, spec_config, device, *, watermark_key=None):
            calls.append((sampler, spec_config, device, watermark_key))

    rs_module = _stub(
        monkeypatch,
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
        RejectionSampler=_RejectionSampler,
        rejection_sample=lambda *a, **k: None,
        gather_draft_sampled=lambda *a, **k: None,
        get_num_sampled_and_rejected=lambda *a, **k: None,
        compute_topk_scores=lambda *a, **k: None,
    )
    rsu_module = _stub(
        monkeypatch,
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils",
        rejection_sample=lambda *a, **k: None,
    )
    target_spec_module = _stub(
        monkeypatch,
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator",
        prepare_prefill_inputs=lambda *a, **k: None,
    )

    batch_module = load_overlay("worker/v2/batch_910a.py")
    eager_module = load_overlay("worker/v2/sample/eager_910a.py")
    spec_module = load_overlay("worker/v2/sample/spec_910a.py")
    block_table_module = _stub(
        monkeypatch,
        "vllm_ascend.worker.v2.block_table",
        AscendBlockTables=type("AscendBlockTables", (), {}),
    )
    for name, module in (
        ("vllm_ascend.worker.v2.batch_910a", batch_module),
        ("vllm_ascend.worker.v2.sample.eager_910a", eager_module),
        ("vllm_ascend.worker.v2.sample.spec_910a", spec_module),
        ("vllm_ascend.worker.v2.block_table", block_table_module),
    ):
        parent_name, child = name.rsplit(".", 1)
        setattr(sys.modules[parent_name], child, module)
        monkeypatch.setitem(sys.modules, name, module)

    patch_module = load_overlay("patch/worker/patch_910a.py")

    assert target_spec_module.prepare_prefill_inputs is spec_module.prepare_prefill_inputs
    assert rs_module.gather_draft_sampled is spec_module.gather_draft_sampled
    assert rs_module.rejection_sample is spec_module.rejection_sample
    assert rsu_module.rejection_sample is spec_module.rejection_sample
    assert rs_module.compute_topk_scores is eager_module.compute_topk_scores
    assert rs_module._flatten_sampled_kernel is spec_module.flatten_sampled_kernel
    assert rs_module.get_num_sampled_and_rejected is patch_module.get_num_sampled_and_rejected
    assert sample_modules["logprob"].compute_token_logprobs is eager_module.compute_token_logprobs

    # AR supplies an output-only buffer; mask incomplete prefills and padding.
    counts = torch.full((4,), -99, dtype=torch.int32)
    seq, idx, prefill = torch.tensor([3, 2, 3]), torch.tensor([1, 0, -1]), torch.tensor([5, 3])
    sampled, rejected = sample_modules["sampler"].get_num_sampled_and_rejected(
        counts, seq, torch.arange(4), idx, prefill, single_token=True
    )
    assert sampled is counts and sampled.tolist() == [1, 0, 0, -99]
    assert rejected[:3].tolist() == [0, 0, 0]
    # MTP keeps counts from verification, including a rejected draft.
    sampled, rejected = rs_module.get_num_sampled_and_rejected(
        torch.tensor([2, 1]), torch.tensor([4, 5]), torch.tensor([0, 2, 4]), idx[:2], prefill
    )
    assert sampled.tolist() == [2, 1] and rejected.tolist() == [0, 1]

    spec_config = SimpleNamespace(
        num_speculative_tokens=1,
        rejection_sample_method="standard",
        draft_sample_method="greedy",
        enable_adaptive_verification=False,
    )
    sampler = SimpleNamespace(
        return_sampling_mask=False,
        trace_replay_state=None,
        use_fp64_gumbel=False,
    )
    rs_module.RejectionSampler(sampler, spec_config, "cpu")
    assert calls[-1] == (sampler, spec_config, "cpu", None)

    with pytest.raises(NotImplementedError, match="watermarking"):
        rs_module.RejectionSampler(sampler, spec_config, "cpu", watermark_key=123)
    for name, value, match in (
        ("num_speculative_tokens", 2, "only k=1"),
        ("rejection_sample_method", "synthetic", "only 'standard'"),
        ("draft_sample_method", "probabilistic", "greedy drafting"),
        ("enable_adaptive_verification", True, "adaptive verification"),
    ):
        bad = SimpleNamespace(**{**vars(spec_config), name: value})
        with pytest.raises(NotImplementedError, match=match):
            rs_module.RejectionSampler(sampler, bad, "cpu")
    with pytest.raises(NotImplementedError, match="sampling-mask"):
        rs_module.RejectionSampler(
            SimpleNamespace(return_sampling_mask=True, trace_replay_state=None),
            spec_config,
            "cpu",
        )
    with pytest.raises(NotImplementedError, match="greedy target"):
        rs_module.RejectionSampler(
            SimpleNamespace(
                return_sampling_mask=False,
                trace_replay_state=None,
                use_fp64_gumbel=True,
            ),
            spec_config,
            "cpu",
        )
    with pytest.raises(NotImplementedError, match="trace replay"):
        rs_module.RejectionSampler(
            SimpleNamespace(return_sampling_mask=False, trace_replay_state=object()),
            spec_config,
            "cpu",
        )
