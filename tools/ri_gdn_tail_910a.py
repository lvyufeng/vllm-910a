# SPDX-License-Identifier: Apache-2.0
"""Join paged GDN, gate normalization and the TP output sum in one recording.

Leave QKVZ and B/A with the original projections. Enter at the validated GDN
custom-op boundary, after the connector wait, and finish page writes before
the connector save. Only the matching view of that call's core output can
consume its precomputed projection. Long prompt rows use the ordinary path.
"""

from functools import partial

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_pages_910a as pages
    from .ri_projection_910a import _sites
    from .ri_segment_910a import _domain
else:
    import ri_pages_910a as pages
    from ri_projection_910a import _sites
    from ri_segment_910a import _domain


class _TailRegion(pages._PagedRegion):
    def __init__(self, gdn, layer, x, b, a, lib, transfer, reduce):
        super().__init__(gdn, layer, x, b, a, lib, transfer)
        self.reduce = reduce
        self.norm, self.weight = layer.norm, layer.out_proj.weight
        self.signature_at_capture = self._fixed(layer)
        self.z = x.new_empty(self.out.shape)
        self.core = torch.empty_like(self.z)
        self.result = x.new_empty((self.n, 2048))

    def _fixed(self, layer):
        norm = layer.norm
        return (
            self.signature(norm.weight),
            self.signature(layer.out_proj.weight),
            norm.group_size,
            norm.activation,
            norm.norm_before_gate,
            norm.eps,
        )

    def stage(self, layer, slots, offset, x, b, a, z, publish):
        if self._fixed(layer) != self.signature_at_capture:
            raise RuntimeError("GDN gate or projection storage changed")
        self.prepare(layer, slots, offset, x, b, a, publish)
        self.z.copy_(z)

    def compute(self):
        self._transition()
        self.core.copy_(self.gdn._gated_norm(self.norm, self.out, self.z))
        self._project()
        self.commit(self)

    def _project(self):
        shard = F.linear(self.core.view(self.n, -1), self.weight)
        self.result.copy_(self.reduce(shard))

    def _poison(self):
        for t in (
            self.physical,
            *self.inputs[:2],
            *self.states,
            self.out,
            self.window,
            self.updates,
            self.core,
            self.result,
        ):
            t.fill_(float("nan"))

    def _run(self, replay):
        self._poison()
        replay()

    def _replay(self, replay, slots, offset, publish):
        if publish:
            self.route(slots, offset, True)
        self._run(replay)
        return []

    def _compare(self, refs, expected, prior, pages_after):
        errors = []
        for name, ref in refs.items():
            got = getattr(self, name)
            if not torch.isfinite(ref.cpu()).all() or not pages._bitwise_equal(got, ref):
                errors.append(name)
        # Padding and the unused tail column may contain arbitrary bytes.
        if not pages._bitwise_equal(self.physical, expected):
            errors.append("packed window")
        for i, (value, ref) in enumerate(zip(prior, pages_after, strict=True)):
            if not pages._bitwise_equal(value, ref):
                errors.append(f"page {i}")
        return errors

    def checked(self, replay, layer, original, agree, slots, offset, x, b, a, z, *, record, retain=None):
        conv, ssm = self.pools
        prior = (conv[slots[0]], *(ssm[i] for i in slots))
        saved = tuple(t.clone() for t in prior)
        prev, *columns = saved
        hist = prev if prev.shape[1] == x.shape[1] else prev.T
        spec = len(slots) == 2
        raw, window, *states = self.reference(
            layer, hist if spec else hist[:3], columns[offset], x, b, a, offset, spec
        )
        core = self.gdn._gated_norm(layer.norm, raw, z).to(x.dtype)
        # The reference uses the actual vLLM projection and its usual TP group.
        output, bias = original(core.reshape(self.n, -1))
        expected = prev.clone()
        dest = expected if expected.shape[1] == x.shape[1] else expected.T
        dest[: len(window)].copy_(window)
        updates = torch.stack(states).to(ssm.dtype)
        committed = (expected, *updates.unbind(0), *columns[self.n :])
        refs = {"out": raw, "window": window, "updates": updates, "core": core, "result": output}
        try:
            # Snapshot before the first warm-up too. It must be read-only,
            # and a failed recording must not strand any selected page.
            if replay is None:
                replay = record(self)
            for publish in (False, True):
                errors = self._replay(replay, slots, offset, publish)
                if bias is not None:
                    errors.append("bias")
                if not errors:
                    try:
                        errors.extend(self._compare(refs, expected, prior, committed if publish else saved))
                    except (RuntimeError, ValueError) as exc:
                        # A failed readback after the sum must not skip the
                        # host vote and leave healthy peers with new pages.
                        errors.append(f"page readback: {exc}")
                failures = agree(errors)
                if failures or errors:
                    raise RuntimeError(f"GDN tail mismatch publish={publish}: {failures or errors}")
            if retain is not None:
                # A downstream consumer can extend rollback through the actual
                # projection handoff, without taking a second page snapshot.
                retain(prior, saved, committed)
            return replay
        except BaseException:
            for dst, src in zip(prior, saved, strict=True):
                dst.copy_(src)
            raise


class GdnTail(pages.PagedGdn):
    region_type = _TailRegion

    def __init__(self, gdn, lib, verify, reduce, agree, **kwargs):
        super().__init__(gdn, lib, verify, **kwargs)
        self.reduce, self.agree = reduce, agree
        self.pending = None
        self.projections = self.prefills = 0

    def install(self, stack, layers):
        stack.callback(self.close)
        for layer in layers:
            proj = layer.out_proj
            if (
                any(hasattr(layer, name) for name in ("_ri_gdn_tail_910a", "_ri_pages_910a", "_ri_recurrent_910a"))
                or "forward" in vars(proj)
                or getattr(layer, "use_packed_gdn", False)
                or getattr(layer, "gqa_interleaved_layout", False)
                or getattr(proj, "pcp_group", None) is not None
            ):
                raise ValueError("Incompatible GDN layout or existing replay hook")
            layer._ri_gdn_tail_910a = partial(self, layer, proj.forward)
            stack.callback(delattr, layer, "_ri_gdn_tail_910a")
            proj.forward = partial(self.project, layer, proj.forward)
            stack.callback(delattr, proj, "forward")

    def _prepare(self, layer, slots, offset, x, b, a, z, core):
        self._validate(layer, slots, offset, x, b, a)
        n = len(x)
        shape = (n, 32 // layer.tp_size, 128)
        if (
            z is None
            or any(t.shape != shape or t.device != x.device or t.dtype != x.dtype for t in (z, core))
            or not core.is_contiguous()
            or layer.out_proj.weight.shape != (2048, 4096 // layer.tp_size)
        ):
            raise ValueError("Invalid gated GDN output layout")
        region, replay = self.graphs.get((id(layer), n), (None, None))
        if region is None:
            region = self.region_type(self.gdn, layer, x, b, a, self.lib, self.transfer, self.reduce)
        region.stage(layer, slots, offset, x, b, a, z, replay is not None and not self.verify)
        return region, replay

    def _record(self, region):
        return self.stack.enter_context(self.record(region))

    def _copy_core(self, core, region):
        core.copy_(region.core)

    def _execute(self, region, replay, layer, original, slots, offset, x, b, a, z):
        if replay is None or self.verify:
            replay = region.checked(
                replay, layer, original, self.agree, slots, offset, x, b, a, z, record=self._record
            )
            self.checked += 1
        else:
            replay()
        return replay

    def __call__(self, layer, original, slots, offset, x, b, a, z, core):
        if self.pending is not None:
            raise RuntimeError("Unconsumed GDN projection")
        try:
            region, replay = self._prepare(layer, slots, offset, x, b, a, z, core)
            first = replay is None
            replay = self._execute(region, replay, layer, original, slots, offset, x, b, a, z)
            self._copy_core(core, region)
            self.pending = layer, core, region
            if first:
                self.graphs[id(layer), region.n] = region, replay
            self.calls += 1
            self.rows += region.n
            self.second_column += offset
            self.remaps += int(self.last.get(id(layer), slots) != slots)
            self.last[id(layer)] = slots
        except BaseException:
            self.close()
            raise

    def project(self, layer, original, input_):
        if self.closed:
            raise RuntimeError("Inactive GDN tail projection")
        if self.pending is None:
            if len(input_) <= 2:
                raise RuntimeError("Missing GDN tail projection")
            self.prefills += 1
            return original(input_)
        owner, core, region = self.pending
        if owner is not layer or region.signature(input_) != region.signature(core.view(region.n, -1)):
            raise RuntimeError("Unexpected GDN tail projection boundary")
        region.bind_stream()
        self.pending = None
        self.projections += 1
        return region.result.clone(), None

    def stats(self):
        if self.pending is not None:
            raise RuntimeError("Unconsumed GDN projection")
        return dict(super().stats(), projections=self.projections, prefills=self.prefills)

    def close(self):
        self.pending = None
        super().close()


def attach(stack, runner, path, verify, *, fused_path=None):
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm_ascend.attention import gdn_910a

    tp = get_tp_group()
    if (
        tp.world_size not in (4, 8)
        or get_pp_group().world_size != 1
        or getattr(tp.device_communicator, "quantized_ar", None) is not None
        or gdn_910a._fused_ssm is not None
    ):
        raise ValueError("Expected TP4 or TP8 unquantized attention output sums")
    _sites(runner, tp)
    layers = [b.linear_attn for b in runner.get_model().model.layers if getattr(b, "linear_attn", None) is not None]
    if len(layers) != 30 or any(layer.tp_size != tp.world_size for layer in layers):
        raise ValueError("Expected 30 local GDN sites")
    factory = GdnTail
    if fused_path is not None:
        if __package__:
            from .ri_fused_tail_910a import FusedGdnTail, load
        else:
            from ri_fused_tail_910a import FusedGdnTail, load
        if (
            not verify
            or tp.world_size != 8
            or (runner.speculator is not None and getattr(runner.speculator, "num_speculative_steps", None) != 1)
        ):
            raise ValueError("Fused GDN tail requires verified TP8 AR or k=1")
        factory = partial(FusedGdnTail, driver=load(gdn_910a, fused_path))
    reduce, _, agree = _domain(stack, tp)
    op = factory(gdn_910a, pages.library(path), verify, reduce, agree)
    op.install(stack, layers)
    return op
