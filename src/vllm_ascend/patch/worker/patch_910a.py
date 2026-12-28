# SPDX-License-Identifier: Apache-2.0
"""Bind torch implementations only in a 910A vLLM worker."""

import sys

import torch
from vllm.v1.attention.ops import metadata
from vllm.v1.worker.gpu import buffer_utils, input_batch, model_runner
from vllm.v1.worker.gpu.mm.rope import RopeState
from vllm.v1.worker.gpu.sample import (
    bad_words,
    gumbel,
    logit_bias,
    logprob,
    min_p,
    penalties,
    sampler,
    states,
)
from vllm.v1.worker.gpu.spec_decode import rejection_sampler, rejection_sampler_utils
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as target_dependent_ar_speculator

from vllm_ascend.worker.v2 import batch_910a as batch
from vllm_ascend.worker.v2.block_table import AscendBlockTables
from vllm_ascend.worker.v2.sample import eager_910a as eager
from vllm_ascend.worker.v2.sample import spec_910a as spec


def apply_write(self):
    if not self._staged_write_indices:
        return
    # The upstream staging pool handles mixed arrays, lists and deferred chunks.
    values = self.write_contents.copy_chunks_to_uva(self._staged_chunks(), self._staged_write_len)
    offset = 0
    for row, start, end in zip(self._staged_write_indices, self._staged_write_starts, self._staged_write_cu_lens):
        self.gpu[row].view(-1)[start : start + end - offset].copy_(values[offset:end])
        offset = end
    self.clear_staged_writes()


def apply_groups(self, tensors, output_ptrs, output_strides):
    for tensor in tensors:
        tensor.apply_write()


def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
    boundaries = query_start_loc.tolist()
    lengths = prefill_lens.tolist()
    positions = input_positions.cpu().long()
    for i, req in enumerate(idx_mapping.tolist()):
        start, end = boundaries[i : i + 2]
        if start >= end or req < 0:
            continue
        orig = positions[start:end]
        if int(orig[0]) < lengths[req]:
            base = req * self.num_dims
            table = self.prefill_positions.gpu[base : base + self.num_dims]
            src = table.index_select(1, orig.to(table.device))
        else:
            src = (orig + self.get_prefill_delta(req)).expand(self.num_dims, -1)
        self.positions[:, start:end].copy_(src.to(dtype=self.positions.dtype))


def get_num_sampled_and_rejected(
    num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len, single_token=False
):
    n = idx_mapping.numel()
    chunked = (idx_mapping < 0) | (seq_lens[:n] < prefill_len.index_select(0, idx_mapping.clamp_min(0).long()))
    if single_token:
        # vLLM 0.36 AR passes new_empty here. MTP passes verified counts instead.
        num_sampled[:n].fill_(1)
    num_sampled[:n].masked_fill_(chunked, 0)
    rejected = torch.zeros_like(num_sampled)
    rejected[:n] = (cu_num_logits[1 : n + 1] - cu_num_logits[:n] - num_sampled[:n]).masked_fill_(chunked, 0)
    return num_sampled, rejected


metadata.compute_token_to_req_indices = batch.compute_token_to_req_indices
buffer_utils.StagedWriteTensor.apply_write = apply_write
buffer_utils.FusedStagedWriter.apply = apply_groups
RopeState.prepare_positions = prepare_positions
AscendBlockTables.gather_block_tables = batch.gather_block_tables
AscendBlockTables.compute_slot_mappings = batch.compute_slot_mappings
# Model runners also import helpers by value. Cover both worker import orders.
for module in (input_batch, model_runner, sys.modules.get("vllm_ascend.worker.v2.model_runner")):
    if module is not None:
        module.prepare_prefill_inputs = batch.prepare_prefill_inputs
        module.prepare_pos_seq_lens = batch.prepare_pos_seq_lens
        module.combine_sampled_and_draft_tokens = batch.combine_sampled_and_draft_tokens
        module.expand_idx_mapping = batch.expand_idx_mapping
input_batch.post_update = model_runner.post_update = batch.post_update
input_batch.post_update_num_computed_tokens = model_runner.post_update_num_computed_tokens = (
    batch.post_update_num_computed_tokens
)
input_batch.get_num_sampled_and_rejected = sampler.get_num_sampled_and_rejected = get_num_sampled_and_rejected
rejection_sampler.get_num_sampled_and_rejected = get_num_sampled_and_rejected
penalties.bincount = eager.bincount
penalties.apply_penalties = eager.apply_penalties
bad_words.apply_bad_words = eager.apply_bad_words
logit_bias.apply_logit_bias = eager.apply_logit_bias
states.apply_temperature = gumbel.apply_temperature = eager.apply_temperature
states.apply_min_p = min_p.apply_min_p = eager.apply_min_p
sampler.apply_top_k_top_p = states.apply_top_k_top_p = eager.apply_top_k_top_p
sampler.gumbel_sample = gumbel.gumbel_sample = eager.gumbel_sample
logprob.compute_token_logprobs = eager.compute_token_logprobs
logprob.compute_topk_scores = sampler.compute_topk_scores = eager.compute_topk_scores
# rejection_sampler imported these helpers by value before the patch was applied.
rejection_sampler.compute_topk_scores = eager.compute_topk_scores
rejection_sampler._flatten_sampled_kernel = spec.flatten_sampled_kernel

# k=1 MTP standard rejection sampling on the eager worker.
target_dependent_ar_speculator.prepare_prefill_inputs = spec.prepare_prefill_inputs
rejection_sampler.gather_draft_sampled = spec.gather_draft_sampled
rejection_sampler_utils.rejection_sample = rejection_sampler.rejection_sample = spec.rejection_sample

_orig_rejection_sampler_init = rejection_sampler.RejectionSampler.__init__


def _rejection_sampler_init(self, sampler, spec_config, device, *, watermark_key=None):
    if getattr(spec_config, "num_speculative_tokens", None) != 1:
        raise NotImplementedError("910A speculative decoding supports only k=1")
    method = getattr(spec_config, "rejection_sample_method", None)
    if method not in (None, "standard"):
        raise NotImplementedError(f"910A rejection sampling supports only 'standard', got {method!r}")
    draft_method = getattr(spec_config, "draft_sample_method", None)
    if draft_method not in (None, "greedy"):
        raise NotImplementedError("910A MTP supports only greedy drafting")
    if getattr(spec_config, "enable_adaptive_verification", False):
        raise NotImplementedError("adaptive verification is not supported on 910A")
    if getattr(sampler, "use_fp64_gumbel", False):
        raise NotImplementedError("910A MTP supports only greedy target sampling")
    if getattr(sampler, "return_sampling_mask", False):
        raise NotImplementedError("sampling-mask tensors are not supported on 910A")
    if getattr(sampler, "trace_replay_state", None) is not None:
        raise NotImplementedError("trace replay is not supported on 910A")
    # Matches RejectionSampler.__init__'s keyword-only watermark_key; the
    # model runner passes None whenever watermarking is disabled.
    if watermark_key is not None:
        raise NotImplementedError("watermarking is not supported on 910A")
    return _orig_rejection_sampler_init(self, sampler, spec_config, device, watermark_key=watermark_key)


rejection_sampler.RejectionSampler.__init__ = _rejection_sampler_init
