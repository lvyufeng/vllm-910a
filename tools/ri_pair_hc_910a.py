# SPDX-License-Identifier: Apache-2.0
"""Ordered TP8 pair: fuse four delayed HC sites alongside GDN and W8A8.

The sums already belong to the enclosing graph, so record only combine + norm.
No global HC hook and no request storage. Each site owns its native operands.
"""

from functools import partial

import torch

if __package__:
    from . import ri_fused_bridge_910a as native, ri_pair_gdn_910a as gdn_pair
else:
    import ri_fused_bridge_910a as native
    import ri_pair_gdn_910a as gdn_pair


# In addition to the runtime's ordinary mixed absolute/relative verification.
# Only for these fixed synthetic operands, not an accuracy claim for a model.
MAX_ABS = 2e-2


def load(hc, path):
    from vllm_ascend.models.qwen4_exp import fused_hc_910a as fused

    if fused.hc_910a is not hc or hc._hook is not None:
        raise ValueError("Expected an unmodified HC module in the isolated probe")
    return Driver(hc, fused, path)


class Driver:
    def __init__(self, hc, fused, path):
        self.hc = hc
        # Both are synchronous. Only the live copy also evaluates ordinary
        # HC math, with the independent compact injection from the CPU oracle.
        self.eager, self.live = native.runtimes(fused, path, False)

    def stats(self):
        live, eager = self.live.stats(), self.eager.stats()
        for s in (live, eager):
            if (
                not s["sync"]
                or s["errors"]
                or s["fallbacks"]
                or s["verify_mismatches"]
                or s["attempts"] != s["calls"]
                or s["combine_norm_calls"] != s["calls"]
            ):
                raise RuntimeError("Incomplete fused HC pair dispatch")
        return dict(
            hc_live_calls=live["calls"],
            hc_ordinary_checks=live["verify_calls"],
            hc_eager_calls=eager["calls"],
            hc_pair_max_abs=live["max_abs_error"],
        )


def _matches(actual, expected):
    return all(native.bridge._bitwise_equal(got, want) for got, want in zip(actual, expected, strict=True))


class _Site(native.FusedRegion):
    def __init__(self, driver, mixer, states):
        super().__init__(driver.hc, None, mixer, states, oracle=driver.live)
        self.mixer, self.eager = mixer, driver.eager
        self.param_values = self.params.cpu().tolist()
        self.signatures = tuple(map(native.bridge.segment._signature, self.operands))
        self.injection_view = native.bridge.segment._signature(self.inputs[2])
        self.checks = 0

    def check_storage(self):
        if (
            self.layout != native.bridge._affine(self.mixer)
            or self.weight is not self.mixer.hc_norm.weight
            or tuple(self.pointers) != self.addresses
            or len(set(self.addresses)) != 7
            or self.signatures != tuple(map(native.bridge.segment._signature, self.buffers()))
            or self.injection_view != native.bridge.segment._signature(self.inputs[2])
            or any(t.storage_offset() for t in self.buffers())
            or self.params.cpu().tolist() != self.param_values
        ):
            raise RuntimeError("Changed native HC pair operands")

    def checked_reference(self, pending):
        hidden, block, injection = pending
        if injection.storage_offset() or not injection.is_contiguous():
            raise ValueError("Expected an independent compact live HC injection")
        result = self.reference(hidden, block, injection)
        # Freeze all six operands, not just the final normalized output.
        values = (*pending, self.weight.float(), *result)
        self.expected = tuple(t.detach().to("cpu", copy=True) for t in values)
        self.eager_checks = 0
        return result

    def live(self, pending, agree):
        errors = []
        try:
            result = self.checked_reference(pending)
            if self.oracle.stats()["max_abs_error"] > MAX_ABS:
                raise RuntimeError("Fused HC exceeded the synthetic absolute error bound")
        except (ValueError, RuntimeError) as exc:
            errors.append(str(exc))
        failed = agree(errors)
        if errors or failed:
            raise RuntimeError(f"Fused HC live check failed: {failed or errors}")
        return result

    def reference_pair(self, pending):
        # The other eager implementation gets no live operand or graph scratch.
        # Clone even a one-row contiguous slice: its storage offset can be 256.
        hidden, block, injection = pending
        dense = injection.clone(memory_format=torch.contiguous_format)
        result = self.eager.hc_combine_norm(hidden, block, dense, self.weight, *self.layout[1:])
        if result is None:
            raise RuntimeError("Private fused HC reference skipped")
        if _matches((hidden, block, dense, self.weight.float(), *result), self.expected):
            self.eager_checks += 1
        return result

    def record(self, region, pending):
        hidden, block, injection = pending
        for t, width in zip(pending, (8192, 2048, 4), strict=True):
            if t.shape != (self.n, width) or t.device != self.device or t.dtype != torch.float16:
                raise ValueError("Unexpected HC pair input layout")
        self.inputs[1].copy_(hidden)
        self.outputs[0].copy_(block)
        self.padded.zero_()
        self.inputs[2].copy_(injection)
        self.submit_hc(region)
        return self.outputs[1:]

    def poison(self):
        for t in self.operands[:-1]:
            t.fill_(float("nan"))

    def audit(self, expected_checks=2):
        if self.eager_checks != expected_checks:
            return "private eager operands or result"
        if self.params.cpu().tolist() != self.param_values:
            return "shape parameters"
        if self.padded.cpu()[self.n * 4 :].count_nonzero():
            return "nonzero injection padding"
        actual = self.inputs[1], self.outputs[0], self.inputs[2], self.scale, *self.outputs[1:]
        if not _matches(actual, self.expected):
            return "recorded operands or result"
        self.checks += 1
        return None


class _Pair(gdn_pair._Pair):
    def __init__(self, *args, driver, hc_driver):
        super().__init__(*args, driver=driver)
        for block, sample in zip(self.blocks, self.samples, strict=True):
            mixers = block.attn_hyper_connection, block.mlp_hyper_connection
            sample.hc_sites = tuple(_Site(hc_driver, mixer, self.inputs[1]) for mixer in mixers)

    def stage(self, values):
        super().stage(values)
        for sample in self.samples:
            for site in sample.hc_sites:
                site.check_storage()

    def _execute(self, block, pending, history, state, sample, *, eager=False):
        expert = sample.eager if eager else partial(sample.routed, self)
        run = sample.ssm.reference if eager else partial(sample.ssm.record, self)
        combines = tuple(site.reference_pair if eager else partial(site.record, self) for site in sample.hc_sites)
        return self.execute(block, pending, history, state, self.reduce, expert, recurrence=run, combines=combines)

    def poison(self):
        super().poison()
        for sample in self.samples:
            for site in sample.hc_sites:
                site.poison()


class CombinedCheck(gdn_pair.FusedCheck):
    def __init__(self, *args, driver, hc_driver, **kwargs):
        super().__init__(*args, driver=driver, **kwargs)
        self.hc_driver = hc_driver
        self.region_type = partial(_Pair, driver=driver, hc_driver=hc_driver)

    def _live(self, region, index, original, kwargs):
        sites = region.samples[index].hc_sites
        combine = tuple(partial(site.live, agree=self.agree) for site in sites)
        return super()._live(region, index, partial(original, combines=combine), kwargs)

    def _check_ordered(self, region, replay, expected):
        errors = []

        def audited():
            replay()
            for i, sample in enumerate(region.samples, 4):
                for name, site in zip(("attn", "mlp"), sample.hc_sites, strict=True):
                    if error := site.audit():
                        errors.append(f"{i}.{name}: {error}")

        # Both replays contain collectives. Vote after both, even if the first
        # audit found stale scale, hidden state or a bad injection copy.
        super()._check_ordered(region, audited, expected)
        failed = self.agree(errors)
        if failed or errors:
            raise RuntimeError(f"Fused HC replay mismatch: {failed or errors}")

    def stats(self):
        result = super().stats()
        sites = [site for region, _ in self.graphs.values() for s in region.samples for site in s.hc_sites]
        result.update(
            hc_descriptors=len(sites),
            hc_replay_checks=sum(site.checks for site in sites),
            **self.hc_driver.stats(),
        )
        return result
