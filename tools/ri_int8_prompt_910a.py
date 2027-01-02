# SPDX-License-Identifier: Apache-2.0
"""One checked TP4/8 W8A8 prompt recording per layer, with a 16-row grid.

Only the launch *grid* is padded. Each of the four kernels reads its own
live extent from device memory and exits before touching inactive rows.
The caller still routes, merges, reduces and updates caches at the real size.
"""

from collections import Counter

import torch

if __package__:
    from . import ri_int8_910a as ri
else:
    import ri_int8_910a as ri


CAPACITY = 16
# Both quantizers clamp to [-127, 127]. An omitted byte must never look
# correct merely because the token quantized to the sentinel.
_GUARD = -128


def worker_vote(size=8):
    from vllm.distributed import get_pp_group, get_tp_group

    tp = get_tp_group()
    if size not in (4, 8) or tp.world_size != size or get_pp_group().world_size != 1 or tp.cpu_group is None:
        raise ValueError(f"Fixed W8A8 prompt checks require a TP{size} CPU group")
    group = tp.cpu_group

    def vote(tag):
        gathered = [None] * size
        torch.distributed.all_gather_object(gathered, tag, group=group)
        return tag is not None and all(t == tag for t in gathered)

    return vote


def _parameters(n, width):
    # Mirror the local kernel contract independently of the eager op. In
    # particular the second quantizer sees K slots, not one row, per token.
    if not 1 <= n <= CAPACITY or width not in (64, 128):
        raise ValueError("Expected 1..16 rows of a TP4/8 expert shard")
    return ([n, 2048], [n, 8, width, 2048, width // 16, 4], [n * 8, width], [n, 8, width, 2048, 0])


def _layout(t):
    return t.data_ptr(), t.shape, t.dtype, t.device, t.stride()


def _workspace(op, width):
    # Eager and decode can be the first to touch these buffers. Check their
    # widths before any raw submission, not just on the prompt graph.
    tensors = (op.xz, op.sx, op.act, op.az, op.sa)
    expected = (
        ((16, 64, 16, 32), torch.int8),
        ((16, 8), torch.float32),
        ((128, width), torch.float16),
        ((128, width // 32, 16, 32), torch.int8),
        ((128, 8), torch.float32),
    )
    if len({t.data_ptr() for t in (*op.packed, *tensors)}) != 9 or any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != op.device
        or not t.is_contiguous()
        or t.storage_offset()
        or t.data_ptr() % 32
        for t, (shape, dtype) in zip(tensors, expected, strict=True)
    ):
        raise ValueError("Unexpected fixed INT8 expert workspace")
    return tuple(map(_layout, (*op.packed, *tensors)))


def _check_extent(params, n, device, width):
    expected = _parameters(n, width)
    if len(params) != len(expected) or any(
        t.dtype != torch.int32
        or t.device != device
        or not t.is_contiguous()
        or t.data_ptr() % 32
        or t.shape != (len(p),)
        or t.cpu().tolist() != p
        for t, p in zip(params, expected, strict=True)
    ):
        raise RuntimeError("Wrong fixed INT8 live extent")


class _Grid:
    n = CAPACITY  # the host launch dimension never tracks the logical length

    def __init__(self, op, ids, weights):
        self.op, self.lib = op, op.lib
        self.width = op.width
        self.ids, self.weights = ids, weights
        self.x = weights.new_zeros((CAPACITY, 2048))
        self.out = torch.empty_like(self.x)
        self.scratch = tuple(torch.empty_like(t) for t in self.eager_scratch())
        self.params = tuple(ids.new_empty((len(p),)) for p in _parameters(CAPACITY, self.width))
        self.tensors = self.buffers()
        self.layout = tuple(map(_layout, self.tensors))
        if (
            len(self.tensors) != 17
            or len({t.data_ptr() for t in self.tensors}) != 17
            or ids.shape != (CAPACITY, 8)
            or ids.dtype != torch.int32
            or weights.shape != ids.shape
            or weights.dtype != torch.float16
            or any(
                not t.is_contiguous() or t.device != op.device or t.storage_offset() or t.data_ptr() % 32
                for t in self.tensors
            )
        ):
            raise ValueError("Expected aligned fixed-grid expert storage")
        if op.device.type == "npu":
            import torch_npu

            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in self.tensors):
                raise ValueError("Expected base-format expert operands")

    def eager_scratch(self):
        op = self.op
        return op.xz, op.sx, op.act, op.az, op.sa

    def buffers(self):
        return self.x, self.ids, self.weights, *self.op.packed, *self.scratch, self.out, *self.params

    def check_storage(self):
        current = self.buffers()
        if (
            self.op.lib is not self.lib
            or self.op.width != self.width
            or self.layout != tuple(map(_layout, current))
            or any(t is not saved for t, saved in zip(current, self.tensors, strict=True))
            or (hasattr(self, "pointers") and tuple(self.pointers) != tuple(t.data_ptr() for t in current))
        ):
            raise RuntimeError("Fixed INT8 storage changed after recording")

    def stage(self, x, ids, weights):
        self.check_storage()
        if self.ids is not ids or self.weights is not weights:
            raise RuntimeError("Fixed INT8 route bank changed")
        n = len(x)
        self.x.zero_()
        self.x[:n].copy_(x)
        for dst, src in zip(self.params, self.op.params[n], strict=True):
            if _layout(dst)[1:] != _layout(src)[1:]:
                raise RuntimeError("Unexpected eager INT8 parameter layout")
            dst.copy_(src)

    def check_inputs(self, x, weights, ids):
        self.check_storage()
        n = len(x)
        _check_extent(self.params, n, self.op.device, self.width)
        for dst, src in ((self.ids, ids), (self.weights, weights.half()), (self.x, x)):
            actual = dst.cpu()
            if not ri._bitwise_equal(actual[:n], src) or actual[n:].count_nonzero():
                raise RuntimeError("Fixed INT8 operand or padding changed")

    def writes(self, n):
        for t, end in zip(self.scratch, (n, n, 8 * n, 8 * n, 8 * n), strict=True):
            yield t, end
        yield self.out, n

    def poison(self, n):
        for t, end in self.writes(n):
            # The quantizers only write row zero of each zZ tile.
            t.fill_(_GUARD)
            if t.dtype != torch.int8:
                t[:end].fill_(float("nan"))

    def check_writes(self, n, reference):
        for i, ((actual, end), want) in enumerate(
            zip(self.writes(n), (*self.eager_scratch(), reference), strict=True)
        ):
            full = actual.cpu()
            if (full[end:] != _GUARD).any():
                raise RuntimeError(f"Fixed INT8 wrote inactive rows in buffer {i}")
            got, expected = full[:end], want.cpu()[:end]
            if i in (0, 3):
                if (got[:, :, 1:] != _GUARD).any():
                    raise RuntimeError("Fixed INT8 quantizer wrote unused tile lanes")
                got, expected = got[:, :, 0], expected[:, :, 0]
                if (got == _GUARD).any():
                    raise RuntimeError("Missing quantized INT8 activation or out-of-range value")
            if not torch.isfinite(expected).all() or not ri._bitwise_equal(got, expected):
                raise RuntimeError(f"Fixed INT8 differs from live-length eager buffer {i}")


class FixedPromptExpert(ri.ExpertReplay):
    """Reuse the exact-size decode paths and an independent, guarded prompt grid."""

    fixed_prompt = True

    def __init__(self, op, verify, *, routes, site, vote, record=None, tp=8):
        if (
            verify is not True
            or tp not in (4, 8)
            or op.width != 512 // tp
            or not isinstance(routes, ri.DeviceRoutes)
            or not callable(vote)
        ):
            raise ValueError("Fixed INT8 prompts need matching TP4/8 device routes")
        super().__init__(op, verify, record=record, routes=routes)
        self.site, self.vote = site, vote
        self.width = op.width
        self.workspace = _workspace(op, self.width)
        self.shapes = Counter()
        self.prompt_replays = self.tail_checks = self.changes = 0
        self.previous = None
        self._joined = self._dispatch = None
        self.preflights = self.transitions = 0

    def bind_decode(self, stack, site, callback):
        # Only sites 1..39 and draft 40 feed the delayed HC bridge. Position
        # zero, before PLE, must retain the original local-only reader.
        if (
            self.site != site
            or not 1 <= site <= 40
            or self.width != 64
            or self.join is not None
            or self.calls
            or self.closed
            or self.graphs
        ):
            raise ValueError("Expected a fresh fixed-grid TP8 reader at the matching joined site")
        self.join = self._joined = callback
        stack.callback(setattr, self, "join", None)
        stack.callback(setattr, self, "_joined", None)

    def before_sum(self, region, first):
        # Called only after staging BOTH the reader and the shared/HC part.
        # A local validation failure up to this point sends None at the
        # same rendezvous. Never wait for the post-replay vote instead.
        graph = region.graph
        n = graph.n
        x, weights, ids = self._dispatch
        grid = self.graphs[CAPACITY]
        grid.check_storage()
        graph.check_storage()
        _check_extent(grid.params, self.previous, self.op.device, self.width)
        _check_extent(graph.params, n, self.op.device, self.width)
        if (
            n != len(x)
            or self.join is not self._joined
            or graph.join is not self._joined
            or first != (n not in self.graphs)
            or not all(
                ri._bitwise_equal(got, want)
                for got, want in ((graph.x, x), (graph.ids, ids), (graph.weights, weights.half()))
            )
        ):
            raise RuntimeError("Changed joined INT8 decode input or graph owner")
        # Only the four immutable packed weights may be shared with the grid.
        decode = (*region.expert.args[:3], *region.expert.args[7:], *graph.scratch)
        if {t.data_ptr() for t in decode} & {t.data_ptr() for t in grid.tensors}:
            raise RuntimeError("Fixed INT8 prompt and joined decode buffers overlap")
        staged = tuple(t.detach().to("cpu", copy=True) for t in (graph.ids, graph.weights))
        tag = (
            self.site,
            self.calls + 1,
            n,
            "joined",
            first,
            self.prompt_replays,
            self.previous,
            staged[0].tolist(),
            staged[1].view(torch.int16).tolist(),
        )
        # Mark this rendezvous as spent *before* voting. Even disagreement
        # must not trigger a second, unmatched all_gather in the error path.
        self._dispatch = None
        if not self.vote(tag):
            raise RuntimeError("Peer rejected joined INT8 staging or disagreed on layer/rows/routes")
        self.preflights += 1
        self.transitions = self.prompt_replays
        return staged

    def check_recording(self, region, staged):
        # Neither warm-up nor capture may change the routes or extents.
        commands = region.expert
        commands.check_storage()
        graph = region.graph
        _check_extent(graph.params, graph.n, self.op.device, self.width)
        if tuple(commands.pointers) != tuple(t.data_ptr() for t in commands.args) or not all(
            ri._bitwise_equal(t, ref) for t, ref in zip((graph.ids, graph.weights), staged, strict=True)
        ):
            raise RuntimeError("Changed joined INT8 recording operands")
        return self.site, graph.n, self.preflights

    def _prompt(self, x, weights, ids):
        ri._need_task_queue()
        ri._check_stream(self.op, self.stream)
        n = len(x)
        staged = self._validate(x, weights, ids, True)
        first = CAPACITY not in self.graphs
        grid = _Grid(self.op, *staged) if first else self.graphs[CAPACITY]
        grid.check_storage()
        # The reference also prepares the four parameter tensors at exactly n.
        reference = self.op(x, weights, ids)
        grid.stage(x, *staged)
        grid.check_inputs(x, weights, ids)
        if first:
            grid.replay = self.stack.enter_context(self.record(grid))
            grid.check_inputs(x, weights, ids)
        grid.poison(n)
        grid.replay()
        grid.check_inputs(x, weights, ids)
        grid.check_writes(n, reference)
        result = grid.out[:n].clone()
        if first:
            self.graphs[CAPACITY] = grid
            self.first_checked += 1
        self.calls += 1
        self.checked += 1
        self.rows += n
        self.prompt_replays += 1
        self.tail_checks += int(n < CAPACITY)
        self.changes += int(self.previous is not None and self.previous != n)
        self.previous = n
        return result

    def reject(self):
        try:
            self.vote(None)
        finally:
            self.close()

    def __call__(self, x, topk_weights, topk_ids):
        # Prompts and standalone decodes vote after the local op. Joined
        # decode contains collectives, so its vote moves inside before_sum.
        if self.closed:
            raise RuntimeError("Inactive fixed INT8 expert")
        joined = False
        try:
            if not self.verify or self.join is not self._joined or not self.routes.fixed_prompt:
                raise RuntimeError("Inactive or conflicting fixed INT8 expert")
            if x.ndim != 2 or not 1 <= len(x) <= CAPACITY:
                raise ValueError("Expected 1..16 fixed INT8 rows")
            n = len(x)
            if self.op.width != self.width or _workspace(self.op, self.width) != self.workspace:
                raise RuntimeError("Changed fixed INT8 expert width or workspace")
            if n in self.op.params:
                _check_extent(self.op.params[n], n, self.op.device, self.width)
            if self._joined is not None:
                if n > 2 and self.transitions != self.prompt_replays:
                    raise RuntimeError("Unconsumed fixed INT8 prompt")
                if n <= 2:
                    if not self.prompt_replays or self._dispatch is not None:
                        raise RuntimeError("Missing prompt or overlapping joined INT8 dispatch")
                    joined = True
                    self._dispatch = (x, topk_weights, topk_ids)
            run = self._prompt if n > 2 else super().__call__
            result = run(x, topk_weights, topk_ids)
            if joined:
                if self._dispatch is not None:
                    raise RuntimeError("Missing joined INT8 preflight")
                self.shapes[n] += 1
                return result
            # Same logical routes on all shards: exact ids and FP16 weights
            # within the accepted unit distance. Never include routing data in
            # errors or stats.
            tag = (
                self.site,
                self.calls,
                n,
                ri.RouteTag(
                    topk_ids.cpu().tolist(),
                    topk_weights.half().cpu().view(torch.int16).tolist(),
                ),
            )
        except BaseException:
            if joined and self._dispatch is None:
                self.close()
            else:
                self._dispatch = None
                self.reject()
            raise
        try:
            if not self.vote(tag):
                raise RuntimeError("Peer rejected fixed INT8 expert or disagreed on layer/rows/routes")
            self.shapes[n] += 1
            return result
        except BaseException:
            self.close()
            raise

    def prompt_stats(self, readers):
        keys = {n if n <= 2 else CAPACITY for n in self.shapes}
        if (
            self.routes.closed
            or self.routes.graphs.keys() != keys
            or any(
                g.shapes != self.shapes
                or g.graphs.keys() != keys
                or g.changes != self.changes
                or g.previous != self.previous
                or g.checked != g.calls
                or g.calls != sum(g.shapes.values())
                for g in readers
            )
        ):
            raise RuntimeError("Incomplete per-layer INT8 shape coverage")
        return dict(
            expert_shapes={str(n): count * len(readers) for n, count in sorted(self.shapes.items())},
            prompt_graphs=sum(CAPACITY in g.graphs for g in readers),
            prompt_replays=sum(g.prompt_replays for g in readers),
            prompt_tail_checks=sum(g.tail_checks for g in readers),
            prompt_changes=self.changes,
            last_prompt=self.previous,
        )
