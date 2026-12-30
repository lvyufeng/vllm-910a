# SPDX-License-Identifier: Apache-2.0
"""Fixed-input TP8 microbenchmark. Not a worker, decoder or throughput test.

A: W8A8 + local add, then private HCCL + fused HC (two model-RI submissions).
B: identical operations on the same stream and communicator (one submission).
Only the replay loop and the specified execution stream fences are timed.
"""

import statistics
import time

import torch
import torch.distributed as dist

if __package__:
    from . import ri_decode_910a as decode, ri_joined_bridge_910a as joined
else:
    import ri_decode_910a as decode
    import ri_joined_bridge_910a as joined


_WARM = 24
_ITERS = 32
_GROUPS = 12
_SHAPES = (1, 2)
_FENCES = (1, _ITERS)
_VARIANTS = ("split", "joined")
_ORDER = tuple(_VARIANTS[i] for g in range(_GROUPS) for i in ((0, 1, 1, 0) if g % 2 == 0 else (1, 0, 0, 1)))
# One vote per split control, then per shape: input check, warm-ups and timed segments.
EXTRA_VOTES = 10 + len(_SHAPES) * (1 + len(_VARIANTS) + len(_FENCES) * len(_ORDER))


class _First(decode._StreamBound):
    def __init__(self, tail):
        self.tail, self.device = tail, tail.device

    def compute(self):
        t = self.tail
        torch.add(t.inputs[0], t.expert.submit(self), out=t.local)


class _Tail(joined.JoinedRegion):
    def local_shard(self):
        # Read precisely what _First produced. No intermediate copy or fence.
        return self.local


def _outputs(region):
    return region.graph.out, region.local, *region.outputs


def _fixed(region):
    g = region.graph
    return g.x, g.ids, g.weights, *g.params, *region.inputs, region.padded, region.weight, region.params


def _copy(tensors):
    return tuple(t.detach().to("cpu", copy=True) for t in tensors)


def _matches(tensors, expected):
    return all(decode._bitwise_equal(x, y) for x, y in zip(tensors, expected, strict=True))


def _barrier(device):
    pulse = torch.ones((1, 2048), dtype=torch.float16, device="cpu").to(device)

    def wait():
        # c10d is independent of the private communicator inside the graphs.
        dist.all_reduce(pulse, op=dist.ReduceOp.MAX)
        torch.npu.synchronize(device)

    return wait


def _loop(sequence, count, each, sync):
    for _ in range(count):
        for submit in sequence:
            submit()
        if each:
            sync()
    if not each:
        sync()


class Comparison:
    """Use the already-verified joined recording as the reference for the split."""

    def __init__(self, device, agree):
        self.agree = agree
        self.sync = torch.npu.current_stream(device).synchronize
        self.barrier = _barrier(device)
        self.paths = {}
        self.fixed = {}
        self.checks = dict.fromkeys(_SHAPES, 0)

    def _vote(self, errors):
        failed = self.agree(errors)
        if errors or failed:
            raise RuntimeError(f"Split/joined comparison failed: {failed or errors}")

    def before(self, region):
        # Preserve the exact checked route and static operands before even the
        # first warm-up. Never let replay writes become a new baseline.
        self.fixed[region.n] = _copy(_fixed(region)), None

    def validate_inputs(self, region, errors):
        if not _matches(_fixed(region), self.fixed[region.n][0]):
            errors.append(f"joined inputs, rows={region.n}")

    def check(self, stack, region, receiver, replay, expected):
        # The caller has just verified all five outputs against independent
        # eager operations. The two variants share the reader's checked route
        # and output, but never share local sums, HC outputs or scratch.
        n = region.n
        fixed, _ = self.fixed[n]
        if n not in self.paths:
            tail = _Tail(
                region.hc, region.reduce, receiver, region.inputs[0], oracle=region.oracle, graph=region.graph
            )
            tail.stage(receiver, *region.inputs)
            first = stack.enter_context(decode._record(_First(tail)))
            first()  # initialize the tail input before its warm-up and capture
            second = stack.enter_context(decode._record(tail))
            self.paths[n] = {"split": (tail, (first, second)), "joined": (region, (replay,))}
        else:
            tail = self.paths[n]["split"][0]
            if self.paths[n]["joined"][0] is not region or tail.graph is not region.graph:
                raise RuntimeError("Changed expert reader or recording in comparison")
            tail.stage(receiver, *region.inputs)
        self.fixed[n] = fixed, expected
        self._run(n, "split", 1, None)
        self.checks[n] += 1

    def _run(self, n, label, count, fence):
        region, sequence = self.paths[n][label]
        fixed, expected = self.fixed[n]
        for out in _outputs(region):
            out.fill_(float("nan"))
        self.sync()
        # Both the warm-up and the preflight are explicitly untimed.
        elapsed = None
        if fence is None:
            _loop(sequence, count, False, self.sync)
        else:
            self.barrier()
            start = time.perf_counter_ns()
            _loop(sequence, count, fence == 1, self.sync)
            elapsed = time.perf_counter_ns() - start
        errors = []
        if elapsed is not None and elapsed <= 0:
            errors.append("non-positive duration")
        if not _matches(_outputs(region), expected):
            errors.append(f"{label} outputs, rows={n}")
        if not _matches(_fixed(region), fixed):
            errors.append(f"{label} inputs, rows={n}")
        self._vote(errors)
        return elapsed

    def measure(self):
        if self.checks != {1: 5, 2: 5}:
            raise RuntimeError("Incomplete split replay preflight")
        samples = []
        for n in _SHAPES:
            errors = []
            for label, (region, sequence) in self.paths[n].items():
                region.bind_stream()
                region.expert.check_storage()
                if len(sequence) != (2 if label == "split" else 1) or not _matches(
                    _fixed(region), self.fixed[n][0]
                ):
                    errors.append(f"changed {label} setup, rows={n}")
            self._vote(errors)
            for label in _VARIANTS:
                self._run(n, label, _WARM, None)
            for fence in _FENCES:
                for index, label in enumerate(_ORDER):
                    elapsed = self._run(n, label, _ITERS, fence)
                    samples.append([n, fence, index, label, elapsed])
        return samples


def _distribution(values):
    # Nearest-rank p90; keep the original chronological samples including tails.
    return dict(
        median_us=statistics.median(values),
        p90_us=sorted(values)[(9 * len(values) + 9) // 10 - 1],
        max_us=max(values),
        samples_us=values,
    )


def _summary(n, fence, costs):
    split, combined = (_distribution(costs[key]) for key in _VARIANTS)
    savings = [
        statistics.mean(costs["split"][i : i + 2]) - statistics.mean(costs["joined"][i : i + 2])
        for i in range(0, 2 * _GROUPS, 2)
    ]
    return dict(
        rows=n,
        sync_every=fence,
        split=split,
        joined=combined,
        reduction_pct=100 * (1 - combined["median_us"] / split["median_us"]),
        paired_median_saving_us=statistics.median(savings),
        joined_wins=sum(d > 0 for d in savings),
    )


def summarize(ranks):
    """Validate the full schedule, then take the slowest rank *per segment*."""
    count = len(_SHAPES) * len(_FENCES) * len(_ORDER)
    if len(ranks) != 8 or any(not isinstance(r, list) or len(r) != count for r in ranks):
        raise RuntimeError("Incomplete TP8 timing samples")
    conditions = []
    cursor = 0
    for n in _SHAPES:
        for fence in _FENCES:
            costs = {key: [] for key in _VARIANTS}
            for index, label in enumerate(_ORDER):
                durations = []
                for rank, samples in enumerate(ranks):
                    row = samples[cursor]
                    if (
                        not isinstance(row, list)
                        or len(row) != 5
                        or any(type(row[k]) is not int for k in (0, 1, 2, 4))
                        or row[:4] != [n, fence, index, label]
                        or not 0 < row[4] < 2**63
                    ):
                        raise RuntimeError(f"Invalid TP8 timing sample: rank={rank} segment={cursor}")
                    durations.append(row[4])
                costs[label].append(max(durations) / (_ITERS * 1000))
                cursor += 1
            conditions.append(_summary(n, fence, costs))
    return dict(
        scope="fixed_input_replay_only",
        split_graphs_per_rank=2 * len(_SHAPES),
        joined_graphs_per_rank=len(_SHAPES),
        checked_inputs_per_variant=10,
        warmup_per_shape_variant=_WARM,
        iterations_per_segment=_ITERS,
        segments_per_rank=count,
        groups=_GROUPS,
        order="ABBA/BAAB (A=split, B=joined)",
        aggregation="max_rank_per_segment",
        conditions=conditions,
    )
