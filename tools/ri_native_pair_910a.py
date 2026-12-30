# SPDX-License-Identifier: Apache-2.0
"""Read-only TP8 layer 4/5 diagnostic on the worker's verified W8A8 route bank.

Only the private ordered pair uses native GDN and HC. The original blocks still
own routing, page updates and both return values. No global operator hooks.
"""

from functools import partial

import torch

if __package__:
    from . import ri_fused_tail_910a as tail, ri_ordered_pair_910a as ordered
    from . import ri_pair_hc_910a as combined, ri_segment_910a as segment
else:
    import ri_fused_tail_910a as tail
    import ri_ordered_pair_910a as ordered
    import ri_pair_hc_910a as combined
    import ri_segment_910a as segment


def factory(blocks, hooks, hc, gdn, gdn_path, hc_path):
    for block, hook in zip(blocks, hooks, strict=True):
        owner = block.mlp.experts
        if (
            hook.graph.graphs
            or hook.graph.routes.calls
            or "stage" in vars(hook.graph.routes)
            or "_maybe_fused_muls_add" in vars(owner)
            or any(hasattr(block.linear_attn, name) for name in ("_ri_gdn_tail_910a", "_ri_prompt_910a"))
            or getattr(block.mlp, "defer_shared_add", False)
            or not owner._needs_final_output_reduction()
            or owner._shared_gate_add_enabled
            or owner._megamoe_shared_expert_fused
            or owner.ascend_shared_experts.multistream_overlap
            or owner.moe_config.tp_group.world_size != 8
            or owner.moe_config.pcp_size != 1
            or owner.moe_config.dp_size != 1
        ):
            raise ValueError("Native pair needs unused verified readers and two plain TP8 merges")
    driver = tail.load(gdn, gdn_path)
    hc_driver = combined.load(hc, hc_path)
    return partial(NativePairCheck, hooks=hooks, driver=driver, hc_driver=hc_driver)


def _checked(agree, phase, fn, *args):
    # No rank may enter the next private collective on a local check failure.
    try:
        result = fn(*args)
        errors = []
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        result = None
        errors = [str(exc)]
    failed = agree(errors)
    if errors or failed:
        raise RuntimeError(f"Native pair {phase} failed: {failed or errors}")
    return result


class _Sample(ordered._Sample):
    def _dispatch(self, original, ids, weights, check):
        if not check or self.source is not None:
            raise RuntimeError("Expected exactly one checked dispatch in this block")
        result = original(ids, weights, check)
        # Freeze at the audit, not after the merge: a subsequent in-range ID
        # change in the shared bank is just as wrong as an invalid address.
        self.source = tuple(t.detach().to("cpu", copy=True) for t in (ids, weights.half()))
        return result

    def observe(self, block, original, kwargs):
        routes = block.mlp.experts.routed_experts.quant_method.apply.graph.routes
        if "stage" in vars(routes):
            raise RuntimeError("Unexpected route tap")
        self.source = None
        routes.stage = partial(self._dispatch, routes.stage)
        try:
            return super().observe(block, original, kwargs)
        finally:
            del routes.stage

    def snapshot(self, hook, before):
        super().snapshot(hook, before)
        if not segment._bitwise_equal(self.refs["merge.local"], self.refs["shared"] + self.refs["routed"]):
            raise RuntimeError("Expected unscaled TP-local expert sum")
        if not hasattr(self, "params"):
            self.params = tuple(t.detach().to("cpu", copy=True) for t in self.command.args[13:])
        self.validate()

    def validate(self):
        cmd = self.command
        self.expert.validate()
        if self.source is None or not combined._matches((cmd.ids, cmd.weights), self.source):
            raise RuntimeError("Private route differs from the checked dispatch")
        if not combined._matches(cmd.args[13:], self.params) or (
            hasattr(cmd, "pointers") and tuple(cmd.pointers) != tuple(t.data_ptr() for t in cmd.args)
        ):
            raise RuntimeError("Changed W8A8 launch operands")
        for step in self.ssm.steps:
            step.check_storage()
        for site in self.hc_sites:
            site.check_storage()


class _Pair(combined._Pair):
    sample_type = _Sample

    def __init__(self, *args, agree, **kwargs):
        super().__init__(*args, **kwargs)
        self.agree = agree
        self.input_layout = tuple(map(segment._signature, self.inputs))
        self.isolation_checks = self.injection_checks = 0

    def stage(self, values):
        if self.input_layout != tuple(map(segment._signature, self.inputs)):
            raise RuntimeError("Rebound staged pair operand")
        super().stage(values)
        self.staged = segment._snapshot([values])[0]

    def validate(self):
        self.bind_stream()
        if self.input_layout != tuple(map(segment._signature, self.inputs)) or not combined._matches(
            self.inputs, self.staged
        ):
            raise RuntimeError("Changed private HC tuple or GDN history")
        if self.layout != tuple(map(segment._signature, segment._weights(self.blocks))):
            raise RuntimeError("Changed pair weights")
        for sample in self.samples:
            sample.validate()

    @staticmethod
    def _combine(first, site, pending):
        if first:
            # A one-row slice can be contiguous and still have offset 256.
            hidden, block, injection = pending
            dense = injection.clone(memory_format=torch.contiguous_format)
            return site.checked_reference((hidden, block, dense))
        result = site.reference_pair(pending)
        if site.eager_checks != 1:
            raise RuntimeError("HC eager inputs or results differ")
        return result

    @staticmethod
    def _recurrence(first, plan, state, *operands, store_prefix):
        driver = plan.driver
        if first:
            metrics, raw, columns = plan.checked_reference(driver.live, state, operands)
            driver.max_abs_raw = max(driver.max_abs_raw, metrics["max_abs_output"])
            driver.max_abs_prefix = max(driver.max_abs_prefix, metrics["max_abs_store"])
        else:
            columns = []
            try:
                raw = driver.eager._fuse(state.clone(), *operands, lambda i, s: columns.append(s.clone()))
            except driver.fused._Unsupported as exc:
                raise RuntimeError("Private GDN reference skipped") from exc
            if not combined._matches((state, *operands, raw, *columns), (*plan.expected, *plan.columns)):
                raise RuntimeError("GDN eager operands, raw vector or FP32 prefixes differ")
        for i, column in enumerate(columns):
            store_prefix(i, column)
        return raw

    def _reference(self, block, pending, history, state, sample, *, first):
        def recurrence(*args, store_prefix):
            run = partial(self._recurrence, first, sample.ssm, store_prefix=store_prefix)
            return _checked(self.agree, "GDN", run, *args)

        combines = tuple(partial(_checked, self.agree, "HC", self._combine, first, s) for s in sample.hc_sites)
        expert = partial(_checked, self.agree, "expert", sample.eager)
        return self.execute(
            block, pending, history, state, self.reduce, expert, recurrence=recurrence, combines=combines
        )

    def reference(self, first):
        return self.evaluate(execute=partial(self._reference, first=first))

    def audit(self):
        self.validate()
        injection_in = self.staged[2]
        for i, (sample, outputs) in enumerate(zip(self.samples, self.outputs, strict=True)):
            if error := sample.ssm.audit_recording():
                raise RuntimeError(f"{i + 4}.GDN: {error}")
            values = dict(zip(self.labels[: len(outputs)], outputs, strict=True))
            if not combined._matches(
                (sample.command.x, sample.command.out), (values["mlp.input"], values["routed"])
            ):
                raise RuntimeError(f"{i + 4}.W8A8 activation or output")
            if not segment._bitwise_equal(sample.hc_sites[0].inputs[2], injection_in):
                raise RuntimeError(f"{i + 4}.attn: wrong incoming injection")
            for name, site in zip(("attn", "mlp"), sample.hc_sites, strict=True):
                if error := site.audit(expected_checks=1):
                    raise RuntimeError(f"{i + 4}.{name}: {error}")
                # Slice the *whole* product on CPU, independently of the
                # device view consumed by the next HC site or returned tuple.
                injection = sample.hc_sites[1].inputs[2] if name == "attn" else values["injection"]
                if not segment._bitwise_equal(injection, values[name + ".down"].cpu()[:, 256:260]):
                    raise RuntimeError(f"{i + 4}.{name}: changed injection")
                self.injection_checks += 1
            injection_in = values["injection"]


class NativePairCheck(ordered.OrderedInt8Check):
    def __init__(self, *args, driver, hc_driver, **kwargs):
        super().__init__(*args, **kwargs)
        if driver.gdn is not self.gdn or hc_driver.hc._hook is not None or self.gdn._fused_ssm is not None:
            raise ValueError("Native pair requires untouched live HC and GDN")
        self.driver, self.hc_driver = driver, hc_driver
        self.region_type = partial(_Pair, driver=driver, hc_driver=hc_driver, agree=self.agree)
        self.prefill_rows = 0

    def enter(self, original, **kwargs):
        try:
            return super().enter(original, **kwargs)
        except BaseException:
            self.close()
            raise

    def leave(self, original, **kwargs):
        try:
            return super().leave(original, **kwargs)
        except BaseException:
            self.close()
            raise

    def _stage(self, kwargs):
        def stage():
            if self.hc_driver.hc._hook is not None or self.gdn._fused_ssm is not None:
                raise RuntimeError("Live HC or GDN hook changed")
            ctx, steps, region, replay = super(NativePairCheck, self)._stage(kwargs)
            n = len(kwargs["hidden_states"])
            if steps is None:
                if not 3 <= n <= 16 or any(
                    ctx.attn_metadata[b.linear_attn.prefix].num_actual_tokens != n for b in self.blocks
                ):
                    raise ValueError("Expected one unpadded prompt")
                tag = [n, 0, 0, False]
            else:
                tag = [n, len(steps[0][0]), steps[0][1], replay is None]
            return (ctx, steps, region, replay), [self.calls, self.prefills, *tag]

        result, tag = _checked(self.agree, "staging", stage)
        if self.agree(tag) != dict.fromkeys(range(8), tag):
            raise RuntimeError("Inconsistent native pair shape, recovery or first-use order")
        if result[1] is None:
            self.prefill_rows += tag[2]
        return result

    def _verify_pair(self, region, replay, expected, steps):
        # Snapshot only after both live blocks, but before even the first
        # private warm-up. Include the unused column and wide window on tails.
        def live():
            for block, step, layer in zip(self.blocks, steps, expected, strict=True):
                conv, state = block.linear_attn.kv_cache
                slots = step[0]
                yield (*layer[:3], conv[slots[0]], *(state[s] for s in slots))

        protected = _checked(self.agree, "live snapshot", segment._snapshot, live())

        def unchanged():
            if not all(combined._matches(x, y) for x, y in zip(live(), protected, strict=True)):
                raise RuntimeError("Changed upstream result or selected page")

        # Same verified Top-K on all ranks. Do not send any page data or
        # include raw route values in diagnostic messages.
        routes = [
            [ids.tolist(), weights.view(torch.int16).tolist()]
            for ids, weights in (s.source for s in region.samples)
        ]
        if self.agree(routes) != dict.fromkeys(range(8), routes):
            raise RuntimeError("Inconsistent native pair dispatch across TP ranks")
        guard = partial(_checked, self.agree, "operand check", region.validate)
        guard()
        if replay is None:
            replay = self.stack.enter_context(self.record(region, before_capture=guard))
        _checked(self.agree, "recording isolation", unchanged)
        phases = iter((True, False))

        def reference():
            guard()
            return region.reference(next(phases))

        def run():
            replay()
            region.audit()
            unchanged()

        def audited():
            guard()
            # Also propagate deferred failures reported after the fourth sum.
            _checked(self.agree, "replay", run)
            region.isolation_checks += 1

        comparisons = segment._check_private(
            region,
            audited,
            region.references(expected),
            self.agree,
            measure=partial(segment._measure, labels=region.labels),
            reference=reference,
        )
        segment._accumulate(self.drift, comparisons)
        region.credit(expected, 2)
        return replay

    def stats(self):
        if self.closed:
            raise RuntimeError("Closed native pair")
        stats = super().stats()
        regions = [r for r, _ in self.graphs.values()]
        plans = [s.ssm for r in regions for s in r.samples]
        sites = [site for r in regions for s in r.samples for site in s.hc_sites]
        first, second = self.driver.live.stats(), self.driver.eager.stats()
        hc = self.hc_driver.stats()
        if hc["hc_live_calls"] != hc["hc_ordinary_checks"] or first["calls"] != second["calls"]:
            raise RuntimeError("Missing private native reference")
        stats.update(
            prefill_rows=self.prefill_rows,
            isolation_checks=sum(r.isolation_checks for r in regions),
            injection_checks=sum(r.injection_checks for r in regions),
            gdn_descriptors=sum(len(p.steps) for p in plans),
            gdn_checked_segments=first["calls"],
            gdn_eager_rows=first["fused_launches"] + second["fused_launches"],
            gdn_raw_checks=sum(p.raw_checks for p in plans),
            gdn_max_abs_raw=self.driver.max_abs_raw,
            gdn_max_abs_prefix=self.driver.max_abs_prefix,
            hc_descriptors=len(sites),
            hc_replay_checks=sum(s.checks for s in sites),
            hc_ordinary_checks=hc["hc_ordinary_checks"],
            hc_eager_calls=hc["hc_live_calls"] + hc["hc_eager_calls"],
            hc_pair_max_abs=hc["hc_pair_max_abs"],
        )
        return stats
