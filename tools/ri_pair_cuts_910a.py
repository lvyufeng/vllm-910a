# SPDX-License-Identifier: Apache-2.0
"""Check what remains of a target layer pair when short products run only once.

The private recording consumes this step's real HC and GDN input projection
products and the two local expert contributions.  It is not self-contained:
the ordinary model computes these values, owns every cache write, and always
returns its own outputs. No graph tensor is published to either block.
"""

from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_segment_910a as segment
else:
    import ri_segment_910a as segment


_INTERNAL = (
    "attn.norm",
    "attn.activated",
    "qkvz.input",
    "ba.input",
    "core",
    "attention",
    "mlp.norm",
    "mlp.activated",
    "mlp.input",
    "merge.local",
)


def _projections(block):
    attn, mlp = block.attn_hyper_connection, block.mlp_hyper_connection
    layer = block.linear_attn
    return (
        (attn.input_mix_weight_down_block_inject, "attn.norm", "attn.down"),
        (attn.input_mix_weight_up, "attn.activated", "attn.up"),
        (layer.in_proj_qkvz, "qkvz.input", "qkvz"),
        (layer.in_proj_ba, "ba.input", "ba"),
        (layer.out_proj, "core", "attention"),
        (mlp.input_mix_weight_down_block_inject, "mlp.norm", "mlp.down"),
        (mlp.input_mix_weight_up, "mlp.activated", "mlp.up"),
    )


class _Sample:
    internal = _INTERNAL

    def __init__(self, block, x):
        tp = block.linear_attn.tp_size
        if tp not in (4, 8) or x.dtype != torch.float16 or x.shape not in ((1, 8192), (2, 8192)):
            raise ValueError("Expected one or two complete FP16 HC rows")
        if block.mlp.replicate_shared_expert or not block.mlp.experts._needs_final_output_reduction():
            raise ValueError("Expected sharded expert contributions and one final reduction")
        for mixer in (block.attn_hyper_connection, block.mlp_hyper_connection):
            if (
                not mixer.use_combine
                or mixer.hc_lowrank != 256
                or mixer.hc_count != 4
                or mixer.pad_size != 12
                or mixer.hc_two_stage_max_tokens
                or getattr(mixer, "_textgr_enabled", False)
            ):
                raise ValueError("Expected an ordinary merged HC projection")
        widths = {
            "attn.down": 260,
            "attn.up": 8192,
            "qkvz": 12288 // tp,
            "ba": 64 // tp,
            "mlp.down": 260,
            "mlp.up": 8192,
            "shared": 2048,
            "routed": 2048,
        }
        # A recomputed value is reference-only, never a graph input.
        self.products = {k: x.new_empty((len(x), w)) for k, w in widths.items() if k not in self.internal}
        self.refs = {}
        self.seen = set()
        self.frozen = 0

    def _save(self, name, value):
        if name in self.seen or not torch.is_tensor(value):
            raise RuntimeError(f"Missing or repeated pair observation: {name}")
        self.seen.add(name)
        if name.endswith(".down"):
            if value.ndim != 2 or value.shape[1] != 272:
                raise ValueError("Expected 12 unused HC alignment lanes")
            value = value[:, :260]
        if name in self.products:
            dst = self.products[name]
            if value.shape != dst.shape or value.dtype != dst.dtype or value.device != dst.device:
                raise ValueError(f"Unexpected {name} layout: {value.shape}, {value.dtype}")
            dst.copy_(value)
        else:
            # In particular, the runner's next step mutates merge.local in place.
            self.refs[name] = value.detach().clone()

    def _project(self, source, dest, module, args, result):
        if len(args) != 1:
            raise ValueError("Expected a local projection with one input")
        if isinstance(result, tuple):
            result, bias = result
            if bias is not None:
                raise ValueError("Unexpected deferred bias in pair comparison")
        self._save(source, args[0])
        self._save(dest, result)

    def _merge(self, original, shared, routed, **kwargs):
        self._save("shared", shared)
        self._save("routed", routed)
        out = original(shared, routed, **kwargs)
        self._save("merge.local", out)
        return out

    def observe(self, block, original, kwargs):
        self.seen.clear()
        self.refs.clear()
        owner = block.mlp.experts
        if "_maybe_fused_muls_add" in vars(owner):
            raise ValueError("Existing local merge override")
        with ExitStack() as stack:
            for module, source, dest in _projections(block):
                stack.enter_context(module.register_forward_hook(partial(self._project, source, dest)))
            stack.enter_context(
                block.mlp.register_forward_pre_hook(lambda _, args: self._save("mlp.input", args[0]))
            )
            owner._maybe_fused_muls_add = partial(self._merge, owner._maybe_fused_muls_add)
            stack.callback(delattr, owner, "_maybe_fused_muls_add")
            out = original(**kwargs)
        if self.seen != self.products.keys() | set(self.internal):
            raise RuntimeError("Incomplete live product or reference coverage")
        self.frozen += len(self.products)
        return out


def _mix(hc, mixer, pending, products, name):
    hidden, norm = hc._hc_combine_norm(*pending, mixer.hc_norm.weight, mixer.config.rms_norm_eps, 4)
    low, inj = products[name + ".down"].split((256, 4), dim=-1)
    activated = hc.hc_silu(low, 4)
    x = hc._hc_gate_mix(norm, products[name + ".up"], 4)
    return hidden, x, inj, norm, activated


def cut_block(hc, gdn, block, pending, history, state, reduce, products, *, expert=None):
    hidden, x, inj, norm, activated = _mix(hc, block.attn_hyper_connection, pending, products, "attn")
    layer = block.linear_attn
    core, updates = segment._attention_core(gdn, layer, history, state, products["qkvz"], products["ba"], x.dtype)
    attn = reduce(F.linear(core, layer.out_proj.weight))
    hidden, mlp, inj, norm2, activated2 = _mix(hc, block.mlp_hyper_connection, (hidden, attn, inj), products, "mlp")
    routed = products["routed"] if expert is None else expert(mlp)
    local = products["shared"] + routed
    # The same mixed input feeds two distinct projections. Check both taps.
    internal = (norm, activated, x, x, core, attn, norm2, activated2, mlp, local)
    if expert is not None:
        internal += (routed,)
    return (hidden, reduce(local), inj), (*internal, *updates)


class _CutPair(segment._Pair):
    sample_type = _Sample
    labels = (*_INTERNAL, *segment._LABELS)

    def __init__(self, blocks, values, reduce, execute):
        super().__init__(blocks, values, reduce, execute)
        self.samples = tuple(self.sample_type(block, self.inputs[0]) for block in blocks)
        self.checked = self.internal_checks = self.state_checks = 0

    def _execute(self, block, pending, history, state, sample):
        return self.execute(block, pending, history, state, self.reduce, sample.products)

    def evaluate(self, *, execute=None):
        execute = self._execute if execute is None else execute
        pending = self.inputs[:3]
        outputs = []
        for index, (block, sample) in enumerate(zip(self.blocks, self.samples, strict=True)):
            history, state = self.inputs[3 + 2 * index : 5 + 2 * index]
            pending, other = execute(block, pending, history, state, sample)
            # Never poison the tensors that are reused as recorded inputs.
            count = len(sample.internal)
            values = (*other[:count], *pending, *other[count:])
            outputs.append(tuple(t.contiguous().clone() for t in values))
        return outputs

    def references(self, expected):
        refs = []
        for sample, layer in zip(self.samples, expected, strict=True):
            refs.append((*(sample.refs[name] for name in sample.internal), *layer))
        return refs

    def credit(self, expected, replays):
        self.checked += replays
        self.internal_checks += replays * sum(len(s.refs) for s in self.samples)
        self.state_checks += replays * sum(len(layer) - 4 for layer in expected)

    def compare(self, expected):
        errors = super().compare(self.references(expected))
        if not errors:
            self.credit(expected, 1)
        return errors


class CutCheck(segment.SegmentCheck):
    region_type = _CutPair
    replays_per_check = 2

    def _live(self, region, index, original, kwargs):
        sample = region.samples[index]
        result = sample.observe(self.blocks[index], original, kwargs)
        region.bind_stream()
        bad = [name for name, x in sample.products.items() if not torch.isfinite(x.detach().cpu()).all()]
        failed = self.agree(bad)
        if bad or failed:
            raise RuntimeError(f"Invalid live products at block {index + 4}: {failed or bad}")
        return result

    def stats(self):
        result = super().stats()
        regions = [region for region, _ in self.graphs.values()]
        result.update(
            frozen=sum(s.frozen for r in regions for s in r.samples),
            replays=sum(r.checked for r in regions),
            internal_checks=sum(r.internal_checks for r in regions),
            state_checks=sum(r.state_checks for r in regions),
        )
        return result
