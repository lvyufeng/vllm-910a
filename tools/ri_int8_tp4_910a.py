# SPDX-License-Identifier: Apache-2.0
"""Checked W8A8 for one independent four-way AR replica, never a TP8 split.

Only the routed contribution and local vocabulary projection are replaced.
Both votes and shard identities refer to this engine's own TP group. No
replica-wide or cross-engine communication is added to the model graph.
"""

from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch

if __package__:
    from . import ri_int8_910a as ri, ri_int8_prompt_910a as prompt
    from .fast_worker_910a import _tp4_devices
else:
    import ri_int8_910a as ri
    import ri_int8_prompt_910a as prompt
    from fast_worker_910a import _tp4_devices


WIDTH = 512 // 4
VOCAB = 248320 // 4
# Gate, up, down and vocabulary: one byte per weight, two per row scale.
PACKED_BYTES = 40 * 256 * (3 * WIDTH * 2048 + 2 * (2 * WIDTH + 2048)) + VOCAB * (2048 + 2)
# This is a floor, not a promise about allocator fragmentation or RI overhead.
MIN_FREE = PACKED_BYTES + (2 << 30)


@contextmanager
def _agree(vote, tag):
    """One rendezvous per stage, including a failed local attempt."""
    try:
        yield
    except BaseException:
        vote(None)
        raise
    if not vote(tag):
        raise RuntimeError(f"Peer rejected TP4 W8A8 {tag[0]}")


def _preflight(runner, rank, tp):
    from vllm.distributed import get_dp_group

    group = tp.cpu_group
    if (
        getattr(runner, "speculator", None) is not None
        or get_dp_group().world_size != 1
        or tp.world_size != 4
        or type(rank) is not int
        or not 0 <= rank < 4
        or tp.rank_in_group != rank
        or torch.distributed.get_world_size(group) != 4
        or torch.distributed.get_rank(group) != rank
        or torch.npu.device_count() != 4
        or torch.npu.current_device() != rank
    ):
        raise ValueError("Expected a standalone TP4 AR engine with four visible devices")
    shards = ri._model_shards(runner.get_model(), 40, 4)
    layers, processor, head, _ = shards
    if (
        head.parallel_mode.name != "STANDARD"
        or head.tp_rank != rank
        or head.num_embeddings != 248320
        or head.org_vocab_size != 248320
        or head.num_embeddings_per_partition != VOCAB
        or processor.org_vocab_size != 248320
        or head.shard_indices.org_vocab_start_index != rank * VOCAB
        or head.shard_indices.org_vocab_end_index != (rank + 1) * VOCAB
    ):
        raise ValueError("Wrong TP4 vocabulary partition")
    for layer in layers:
        cfg = layer.moe_config
        if (
            cfg.tp_group is not tp
            or cfg.tp_rank != rank
            or cfg.tp_size != 4
            or cfg.dp_size != 1
            or cfg.pcp_size != 1
            or cfg.is_sequence_parallel
            or cfg.experts_per_token != 8
            or cfg.hidden_dim != 2048
            or cfg.intermediate_size_per_partition != WIDTH
        ):
            raise ValueError("Wrong TP4 expert partition or routing group")
    free, total = torch.npu.mem_get_info()
    if type(free) is not int or type(total) is not int or not MIN_FREE <= free <= total:
        raise RuntimeError(f"Need at least {MIN_FREE} free HBM bytes for TP4 W8A8, found {free}")
    return shards, free


class _HeadCall(ri._HeadCall):
    """Fail together before the unmodified logits processor gathers shards."""

    def __init__(self, *args, vote):
        super().__init__(*args)
        self.vote = vote

    def __call__(self, head, hidden, head_dtype):
        if not self.installed or self.graph.closed:
            raise RuntimeError("Inactive TP4 W8A8 projection")
        try:
            with _agree(self.vote, ("projection", self.calls + 1)):
                if head is not self.head or hidden.shape != (1, 2048) or self.graph.verify is not True:
                    raise ValueError("Expected one selected AR token on the original TP4 head")
                result = self.graph(hidden)
                if result.shape != (1, VOCAB) or result.dtype != torch.float32 or result.device != hidden.device:
                    raise RuntimeError("Wrong TP4 projection result")
        except BaseException:
            self.graph.close()
            raise
        self.calls += 1
        self.rows += 1
        return result


class _Replica:
    def __init__(self, live, rank, free, devices):
        self.live = live
        self.details = dict(
            tp_rank=rank,
            visible_id=devices[rank],
            vocab_start=rank * VOCAB,
            vocab_rows=VOCAB,
            expert_width=WIDTH,
            packed_bytes=PACKED_BYTES,
            free_before=free,
        )

    def stats(self):
        live = self.live
        if (
            live.processor.projection_hook is not live.head_hook
            or not live.head_hook.installed
            or live.head_replay.closed
            or live.head_replay.calls != live.head_hook.calls
            or any(h.layer.quant_method.apply is not h for h in live.hooks)
        ):
            raise RuntimeError("Inactive TP4 W8A8 reader or projection")
        return dict(live.stats(), **self.details)


def attach(stack, runner, expert_library, head_library, verify, *, rank):
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    vote = prompt.worker_vote(4)
    with _agree(vote, ("preflight",)):
        if verify is not True:
            raise ValueError("TP4 W8A8 requires verification")
        devices = _tp4_devices()
        paths = Path(expert_library), Path(head_library)
        if not all(p.suffix == ".so" and p.is_file() for p in paths) or paths[0].samefile(paths[1]):
            raise ValueError("Expected distinct local TP4 expert and vocabulary libraries")
        shards, free = _preflight(runner, rank, tp)
    if not vote(("devices", devices)):
        raise RuntimeError("Inconsistent TP4 visible device order")
    # Roll back even successful ranks if another shard cannot be packed.
    with ExitStack() as pending:
        with _agree(vote, ("install",)):
            live = ri._install_shards(
                pending,
                shards,
                expert_library,
                head_library,
                True,
                device_routes=True,
                fixed_prompt=True,
                vote=vote,
                head_call=partial(_HeadCall, vote=vote),
            )
            if live.head_replay.op.vocab != VOCAB or live.head_replay.op.hidden != 2048:
                raise ValueError("Unexpected local TP4 vocabulary shape")
            replica = _Replica(live, rank, free, devices)
        stack.enter_context(pending.pop_all())
        return replica


def checked_counts(stats, rank, prior, output_rows, devices):
    """Validate rank-specific fields before comparing counters within this replica."""
    expected = dict(
        tp_rank=rank,
        visible_id=devices[rank],
        vocab_start=rank * VOCAB,
        vocab_rows=VOCAB,
        expert_width=WIDTH,
        packed_bytes=PACKED_BYTES,
    )
    free = stats.get("free_before")
    if (
        type(free) is not int
        or free < MIN_FREE
        or any(type(stats.get(k)) is not int or stats[k] != v for k, v in expected.items())
        or (prior and any(prior.get(k) != stats[k] for k in (*expected, "free_before")))
        or type(output_rows) is not int
        or output_rows < 2
        or stats.get("head_calls") != prior.get("head_calls", 0) + output_rows
        or stats.get("calls") != stats["head_calls"] * 40
        or stats.get("head_rows") != stats["head_calls"]
        or stats.get("head_graphs") != 1
    ):
        raise RuntimeError(f"Invalid TP4 W8A8 shard or AR coverage on rank {rank}")
    return {k: v for k, v in stats.items() if k not in expected and k != "free_before"}
