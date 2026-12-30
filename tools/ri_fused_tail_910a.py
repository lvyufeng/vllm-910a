# SPDX-License-Identifier: Apache-2.0
"""Checked TP8 GDN tail: physical pages, native recurrence and one TP sum.

The kernel only sees private FP32 buffers, even for FP16 cache storage. Do
not install an SSM hook: the original prompt and other sites stay untouched.
"""

from collections import Counter
from functools import partial

import torch

if __package__:
    from . import ri_gdn_tail_910a as tail, ri_pair_gdn_910a as native
else:
    import ri_gdn_tail_910a as tail
    import ri_pair_gdn_910a as native


def load(gdn, path):
    driver = native.load(gdn, path)
    # Same preflight as the standalone fused option, but no global installer.
    driver.fused._verify(driver.eager)
    return driver


def _vote(agree, errors, phase):
    failed = agree(errors)
    if errors or failed:
        raise RuntimeError(f"Fused GDN tail {phase} failed: {failed or errors}")


class _Region(tail._TailRegion):
    def __init__(self, *args, driver, agree):
        super().__init__(*args)
        self.agree = agree
        self.ssm = native.Recurrence(driver, self.n, self.states[0])
        self.max_raw = self.max_prefix = 0.0
        self.replays = 0
        self.layout_at_capture = self._layout()

    def _layout(self):
        tensors = (
            *self.pools,
            self.physical,
            self.step,
            self.load.params,
            self.commit.params,
            *self.inputs,
            *self.states,
            self.updates,
            self.out,
            self.window,
            self.z,
            self.core,
            self.result,
        )
        return tuple(map(self.signature, tensors))

    def _check_storage(self):
        if self._layout() != self.layout_at_capture:
            raise RuntimeError("Rebound GDN tail storage")
        for write, op in enumerate((self.load, self.commit)):
            local = self.updates if write else self.inputs[1]
            buffers = (*self.pools, self.physical, local, op.params, self.step)
            if tuple(op.pointers) != tuple(t.data_ptr() for t in buffers) or op.params.cpu().tolist() != [
                *self.layout,
                self.n,
                write,
                0,
            ]:
                raise RuntimeError("GDN page command changed")
        for step in self.ssm.steps:
            step.check_storage()

    def _check_route(self, slots, offset, publish):
        self._check_storage()
        second = slots[1] if len(slots) == 2 else 0
        if self.step.cpu().tolist() != [slots[0], second, offset, int(publish), 0, 0, 0, 0]:
            raise RuntimeError("GDN page route changed")

    def stage(self, layer, slots, offset, x, b, a, z, publish):
        if publish:
            raise RuntimeError("Unchecked fused GDN tail")
        self._check_storage()
        super().stage(layer, slots, offset, x, b, a, z, False)
        self._check_route(slots, offset, False)

    def _ssm(self, state, *args, store_prefix):
        return self.ssm.record(self, state, *args, store_prefix=store_prefix)

    def reference(self, layer, conv, state, x, b, a, offset, spec):
        # Derive all inputs from the actual selected pages, not the gathered
        # copies. Retain FP32 prefixes before rounding to the pool dtype.
        driver = self.ssm.driver
        errors = []
        try:
            history = conv[offset : offset + 3]
            window, y = self.gdn._conv_output(layer, self.gdn._conv_module(layer), history, x, self.n)
            operands = self.gdn._prepare_qkv(layer, y, b, a, 4, 2, 128, 128)
            initial = state.float()
            result, (final, raw, columns) = driver.fused._compare_pair(
                driver.eager, self.gdn, initial, *operands, record_steps=True, atol=2e-3, rtol=1e-2, commit=True
            )
            if not result["passed"] or len(columns) != self.n or not tail.pages._bitwise_equal(final, columns[-1]):
                raise RuntimeError(f"Ordinary and native FP32 recurrence disagree: {result}")
            self.ssm.expect(initial, operands, raw, columns)
            self.max_raw = max(self.max_raw, result["max_abs_output"])
            self.max_prefix = max(self.max_prefix, result["max_abs_store"])
        except (ValueError, RuntimeError, driver.fused._Unsupported) as exc:
            errors.append(str(exc))
        # No peer may enter the ordinary projection collective on failure.
        _vote(self.agree, errors, "reference")
        return raw, window[1:], *columns

    def _replay(self, replay, slots, offset, publish):
        errors = []
        try:
            # Warm-up and recording must not have changed the route. Grant
            # the write only after all peers approved the read-only pass.
            self._check_route(slots, offset, False)
            if publish:
                self.route(slots, offset, True)
                self._check_route(slots, offset, True)
            self.ssm.poison()
        except (ValueError, RuntimeError) as exc:
            errors.append(str(exc))
        _vote(self.agree, errors, "before replay")
        try:
            # Still reach the post-replay vote on a deferred error after
            # the local collective, so peers can restore the selected pages.
            self._run(replay)
            self._check_route(slots, offset, publish)
            if error := self.ssm.audit_recording():
                errors.append(error)
            for i, (got, want) in enumerate(zip(self.states, self.ssm.columns, strict=True)):
                if not tail.pages._bitwise_equal(got, want):
                    errors.append(f"FP32 prefix {i}")
        except (ValueError, RuntimeError) as exc:
            errors.append(str(exc))
        self.replays += 1
        # _TailRegion also checks the cast updates, projection, reduction,
        # complete conv window and unmodified columns before the joint vote.
        return errors


class FusedGdnTail(tail.GdnTail):
    def __init__(self, gdn, lib, verify, reduce, agree, *, driver, **kwargs):
        if verify is not True or driver.gdn is not gdn or gdn._fused_ssm is not None:
            raise ValueError("Fused GDN tail requires an exclusive checked driver")
        super().__init__(gdn, lib, True, reduce, agree, **kwargs)
        self.driver = driver
        self.region_type = partial(_Region, driver=driver, agree=agree)
        self.prompts = Counter()

    def install(self, stack, layers):
        self.layers = tuple(map(id, layers))
        if (
            not layers
            or len(set(self.layers)) != len(layers)
            or any(layer.tp_size != 8 or hasattr(layer, "_ri_prompt_910a") for layer in layers)
        ):
            raise ValueError("Expected distinct TP8 GDN layers and untouched prefill")
        super().install(stack, layers)

    def _prepare(self, layer, slots, offset, x, b, a, z, core):
        # First-use graphs submit warm-up collectives. Agree on order and
        # geometry before those, never on rank-local page addresses.
        result = None
        try:
            if (
                not self.verify
                or layer.tp_size != 8
                or id(layer) != self.layers[self.calls % len(self.layers)]
                or layer.out_proj.weight.dtype != torch.float16
                or layer.out_proj.weight.device != x.device
                or layer.norm.weight.device != x.device
                or layer.norm.weight.shape != (128,)
            ):
                raise ValueError("Invalid fused GDN owner")
            span = (len(x), len(slots), offset)
            if self.calls % len(self.layers) == 0:
                self.span = span
            elif self.span != span:
                raise ValueError("Inconsistent GDN span within one target step")
            result = super()._prepare(layer, slots, offset, x, b, a, z, core)
            tag = dict(
                site=self.layers.index(id(layer)),
                call=self.calls,
                rows=len(x),
                first=result[1] is None,
                columns=len(slots),
                offset=offset,
            )
        except (ValueError, RuntimeError) as exc:
            tag = dict(error=str(exc))
        tags = self.agree(tag)
        if result is None or tags != dict.fromkeys(range(8), tag):
            raise RuntimeError(f"Fused GDN tail staging failed: {tags or tag}")
        return result

    def project(self, layer, original, input_):
        result = super().project(layer, original, input_)
        if len(input_) > 2:
            self.prompts[id(layer), len(input_)] += 1
        return result

    def stats(self):
        stats = super().stats()
        if self.closed:
            raise RuntimeError("Closed fused GDN tail")
        usage = []
        for layer in self.layers:
            counts = [self.prompts[layer, n] for n in range(3, 17)]
            usage.append(
                (counts, [self.graphs[layer, n][0].replays if (layer, n) in self.graphs else 0 for n in (1, 2)])
            )
        if any(item != usage[0] for item in usage):
            raise RuntimeError("Inconsistent fused GDN site coverage")
        regions = [r for r, _ in self.graphs.values()]
        eager = self.driver.eager.stats()
        stats.update(
            prefill_rows=sum(n * count for (_, n), count in self.prompts.items()),
            descriptors=sum(len(r.ssm.steps) for r in regions),
            eager_rows=eager["fused_launches"],
            eager_segments=eager["fused_segments"],
            replays=sum(r.replays for r in regions),
            raw_checks=sum(r.ssm.raw_checks for r in regions),
            max_abs_raw=max((r.max_raw for r in regions), default=0.0),
            max_abs_prefix=max((r.max_prefix for r in regions), default=0.0),
        )
        return stats
