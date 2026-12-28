"""Rank-local FP16 prefill comparisons. Never persist the captured activation tensors."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch

if __package__:
    from .qwen4_trace import _dispatch_owner
else:
    from qwen4_trace import _dispatch_owner


_PLE_ROWS = ("input", "embedding", "kv_input", "kv", "gate", "conv_input", "output")
_GDN_LAYERS = {str(i) for i in range(40) if i % 4 != 3}
_HC_ROWS = tuple(
    f"hc.{branch}.{field}"
    for branch in ("attn", "mlp")
    for field in ("norm", "down", "inject", "activated", "gate")
)
_MOE_ROWS = (
    "shared.input",
    "shared.gate_up",
    "shared.activated",
    "shared.down",
    "shared.gate",
    "shared.local",
    "merge.shared",
    "merge.routed",
    "merge.local",
    "merge.output",
)


def _digest(tensor):
    return hashlib.blake2b(tensor.reshape(-1).view(torch.uint8).numpy(), digest_size=16).hexdigest()


def compare(current, baseline):
    """Compare by execution order, not lexicographic layer name or final token."""
    if not current or (baseline is not None and list(current) != list(baseline)):
        raise ValueError("Empty trace or changed prefill boundary order")
    rows = []
    for name, value in current.items():
        if not value.numel() or not torch.isfinite(value).all():
            raise ValueError(f"Empty or non-finite prefill value at {name}")
        row = {"name": name, "shape": list(value.shape), "dtype": str(value.dtype), "digest": _digest(value)}
        if baseline is not None:
            ref = baseline[name]
            if value.dtype != ref.dtype or value.shape != ref.shape:
                raise ValueError(f"Changed dtype or layout at {name}")
            row["baseline_digest"] = _digest(ref)
            if row["digest"] != row["baseline_digest"]:
                mismatches = value != ref
                row["changed"] = int(mismatches.sum())
                if row["changed"]:
                    index = tuple(mismatches.nonzero()[0].tolist())
                    row.update(
                        index=list(index),
                        before=ref[index].item(),
                        after=value[index].item(),
                        max_abs=(value.double() - ref.double()).abs().max().item(),
                    )
                    if name.endswith(".experts.ids"):
                        sets = (ref.sort(-1).values != value.sort(-1).values).any(-1)
                        row["rerouted_rows"] = sets.nonzero().flatten().tolist()
        rows.append(row)
    return rows


def _override(stack, instance, name, replacement):
    if name in vars(instance):
        raise ValueError(f"Refusing to replace an existing instance override: {name}")
    setattr(instance, name, replacement)
    stack.callback(delattr, instance, name)


def _pad_projection(stack, projection, method_type, sizes):
    """Change the local matmul shape only. No extra rows reach GDN or the cache."""
    method = projection.quant_method
    if (
        type(method) is not method_type
        or projection.weight.shape != (1536, 2048)
        or projection.weight.dtype != torch.float16
        or projection.bias is not None
        or projection.tp_size != 8
        or projection.gather_output
        or projection.custom_op is not None
    ):
        raise ValueError("Expected a plain bias-free FP16 TP8 GDN QKVZ projection")
    original = method.apply

    def padded(layer, x, bias=None):
        if layer is not projection or bias is not None:
            raise ValueError("Unexpected QKVZ owner or bias")
        if x.ndim != 2 or not 1 <= len(x) <= 16 or x.shape[1] != 2048 or x.dtype != torch.float16:
            raise ValueError("Expected 1..16 FP16 QKVZ input rows of width 2048")
        expanded = torch.nn.functional.pad(x, (0, 0, 0, 64 - len(x)))
        result = original(layer, expanded, bias=None)
        if result.shape != (64, 1536) or result.dtype != x.dtype or result.device != x.device:
            raise ValueError("Unexpected padded QKVZ output")
        sizes.append(len(x))
        return result[: len(x)]

    _override(stack, method, "apply", padded)


def _tree_sites(mode):
    if mode not in ("shared", "shared-hc"):
        raise ValueError("Expected a shared or shared-hc tree control")
    branches = ("shared",) if mode == "shared" else ("shared", "attn", "mlp")
    return {f"{i}.{name}": [] for i in range(3) for name in branches}


def _tree_projection(stack, projection, method_type, sizes, *, hc):
    """Temporarily change one GEMM, not the enclosing TP layer or collective."""
    if __package__:
        from .probe_projection_910a import _tree_dot
    else:
        from probe_projection_910a import _tree_dot

    method, weight = projection.quant_method, projection.weight
    if (
        type(method) is not method_type
        or projection.bias is not None
        or projection.custom_op is not None
        or projection.gather_output
        or projection.tp_size != (1 if hc else 8)
        or weight.shape != ((272, 8192) if hc else (128, 2048))
        or weight.dtype != (torch.bfloat16 if hc else torch.float16)
    ):
        raise ValueError("Expected a TP8 shared shard or replicated HC projection")
    # Expand exactly as in the frozen control. Never use HC alignment columns
    # in arithmetic, but preserve the layer's public width when returning.
    host = weight.detach().cpu()[: 260 if hc else 128].float()
    if not torch.isfinite(host).all():
        raise ValueError("Non-finite tree projection weight")
    transposed = host.T.contiguous().to(weight.device, copy=True)

    def apply(layer, x, bias=None):
        if layer is not projection or layer.weight is not weight or bias is not None:
            raise ValueError("Unexpected tree projection owner, weight or bias")
        if (
            x.ndim != 2
            or x.shape[1] != weight.shape[1]
            or not 1 <= len(x) <= 16
            or x.dtype != torch.float16
            or x.device != weight.device
        ):
            raise ValueError("Expected 1..16 FP16 rows for tree projection")
        y = _tree_dot(x.float().T.contiguous(), transposed).half()
        if hc:
            y = torch.nn.functional.pad(y, (0, 12))
        if y.shape != (len(x), len(weight)) or y.dtype != x.dtype or y.device != x.device:
            raise ValueError("Invalid tree projection output")
        sizes.append(len(x))
        return y

    _override(stack, method, "apply", apply)


def _install_tree(stack, layers, method_type, mode):
    calls = _tree_sites(mode)
    for key, sizes in calls.items():
        idx, branch = key.split(".")
        block = layers[int(idx)]
        if branch == "shared":
            projection = block.mlp.shared_expert.gate_up_proj
        else:
            hc = getattr(block, f"{branch}_hyper_connection")
            if (hc.hc_lowrank, hc.hc_count, hc.pad_size) != (256, 4, 12):
                raise ValueError("Unexpected HC split for tree projection")
            projection = hc.input_mix_weight_down_block_inject
        _tree_projection(stack, projection, method_type, sizes, hc=branch != "shared")
    return calls


def _cube_sites(layers=4, ba=False):
    if type(layers) is not int or layers not in (4, 40) or type(ba) is not bool:
        raise ValueError("Cube requires 4 or 40 target layers and an explicit BA choice")
    sites = {f"{i}.{branch}" for i in range(layers) for branch in ("qkv", "shared", "attn", "mlp")}
    if ba:
        sites.update(f"{i}.ba" for i in _GDN_LAYERS if int(i) < layers)
    return sites


class _CubeControl:
    """Override one local projection, keeping the existing layer, TP and cache logic."""

    def __init__(self, stack, key, projection, method_type, library):
        if __package__:
            from .short_projection_910a import banded_hc_weight
        else:
            from short_projection_910a import banded_hc_weight

        self.key, self.library = key, library
        self.layer, self.method, self.weight = projection, projection.quant_method, projection.weight
        self.sizes = []
        self.op = None
        idx, branch = key.split(".")
        self.prefix = f"layer.{idx}."
        self.branch = branch
        self.hc = branch in ("attn", "mlp")
        self.gdn = idx in _GDN_LAYERS
        self.ba_padding = []
        if branch == "ba" and not self.gdn:
            raise ValueError("BA projections belong to GDN layers only")
        shape = (272, 8192) if self.hc else ({"qkv": 1536, "ba": 8, "shared": 128}[branch], 2048)
        if (
            type(self.method) is not method_type
            or projection.bias is not None
            or projection.custom_op is not None
            or projection.gather_output
            or projection.tp_size != (1 if self.hc else 8)
            or self.weight.shape != shape
            or self.weight.dtype != (torch.bfloat16 if self.hc else torch.float16)
        ):
            raise ValueError(f"Unexpected Cube projection at {key}")
        self.source = self.weight.detach().to("cpu", copy=True).contiguous()
        self.encoded = self.source
        self.split = ()
        if self.hc:
            self.encoded, self.inverse, _, self.split = banded_hc_weight(self.source)
            if self.split != ((69,) if key == "3.mlp" else ()):
                raise ValueError(f"Unexpected HC split map at {key}")
        elif not torch.isfinite(self.source).all():
            raise ValueError(f"Non-finite Cube weight at {key}")
        elif branch == "ba":
            # Eight local B/A outputs share a tile. Never pad the token axis or
            # expose the extra columns to the recurrent update.
            self.encoded = torch.nn.functional.pad(self.source, (0, 0, 0, 8))
        _override(stack, self.method, "apply", self.apply)

    def apply(self, layer, x, bias=None):
        if __package__:
            from .short_projection_910a import ShortProjection, restore_hc
        else:
            from short_projection_910a import ShortProjection, restore_hc

        if (
            layer is not self.layer
            or layer.weight is not self.weight
            or layer.quant_method is not self.method
            or bias is not None
        ):
            raise ValueError(f"Unexpected Cube owner, weight or bias at {self.key}")
        if (
            x.ndim != 2
            or not 1 <= len(x) <= 16
            or x.shape[1] != self.weight.shape[1]
            or x.device != self.weight.device
            or x.dtype != torch.float16
        ):
            raise ValueError("Expected 1..16 FP16 input rows for Cube prefill")
        # Use the actual forward stream, which need not be the RPC stream.
        if self.op is None:
            self.op = ShortProjection(self.encoded, self.library, self.weight.device)
            if self.hc:
                self.inverse = self.inverse.to(self.weight.device, copy=True)
        y = self.op(x)
        if y.shape != (len(x), len(self.encoded)) or y.dtype != torch.float32 or y.device != x.device:
            raise ValueError("Unexpected Cube accumulator")
        if self.hc:
            restore_hc(y, self.inverse, self.split)
        elif self.branch == "ba":
            self.ba_padding.append(y[:, 8:].detach().clone())
            y = y[:, :8].contiguous()
        self.sizes.append(len(x))
        return y.half()

    def verify_calls(self, chunks):
        """After uninstall, check coverage, padding and the original weight."""
        source = _digest(self.source)
        if (
            self.sizes != chunks
            or "apply" in vars(self.method)
            or self.layer.quant_method is not self.method
            or self.layer.weight is not self.weight
            or _digest(self.weight.detach().cpu().contiguous()) != source
        ):
            raise ValueError(f"Incomplete Cube calls or unrestored projection at {self.key}")
        if self.branch == "ba" and (
            [len(y) for y in self.ba_padding] != chunks or any(y.cpu().count_nonzero() for y in self.ba_padding)
        ):
            raise ValueError(f"Unexpected BA padding at {self.key}")
        return source

    def verify(self, records, chunks):
        source = self.verify_calls(chunks)
        errors = []
        w = self.source[: 260 if self.hc else len(self.source)].double()
        for i in range(len(chunks)):
            tag = f"{i}.{self.prefix}"
            if self.hc:
                tag += f"hc.{self.branch}."
                x = records[tag + "norm"]
                y = torch.cat([records[tag + "down"], records[tag + "inject"]], -1)
            elif self.branch in ("qkv", "ba"):
                x = records[tag + "attn.input"]
                name = "in_proj_qkvz" if self.gdn else "qkv_proj"
                y = records[tag + ("in_proj_ba" if self.branch == "ba" else name)]
            else:
                x, y = records[tag + "shared.input"], records[tag + "shared.gate_up"]
            if (
                x.dtype != torch.half
                or y.dtype != torch.half
                or x.shape != (chunks[i], w.shape[1])
                or y.shape != (chunks[i], len(w))
            ):
                raise ValueError(f"Unexpected recorded operands at {self.key}")
            ref = x.double() @ w.T
            delta = (y.double() - ref).abs()
            bound = (x.double().abs() @ w.abs().T) * 2e-5 + 1e-7
            # Include the final half-precision rounding, not just the inner product error.
            bound += torch.finfo(torch.half).eps * 0.5 * (ref.abs() + bound)
            if not torch.isfinite(delta).all() or (delta > bound).any():
                raise AssertionError(f"Live Cube output outside numerical guard at {self.key}")
            errors.append(float(delta.max()))
        return dict(calls=self.sizes, source=source, split=list(self.split), max_abs_to_fp64=errors)


def _install_cube(stack, layers, method_type, library, *, cube_layers=4, cube_ba=False):
    controls = {}
    sites = _cube_sites(cube_layers, cube_ba)
    if len(layers) < cube_layers:
        raise ValueError("Too few target layers for Cube prefill")
    for key in sorted(sites):
        idx, branch = key.split(".")
        block = layers[int(idx)]
        if branch == "shared":
            projection = block.mlp.shared_expert.gate_up_proj
        elif branch == "qkv":
            projection = block.linear_attn.in_proj_qkvz if idx in _GDN_LAYERS else block.self_attn.qkv_proj
        elif branch == "ba":
            projection = block.linear_attn.in_proj_ba
        else:
            hc = getattr(block, branch + "_hyper_connection")
            if (hc.hc_lowrank, hc.hc_count, hc.pad_size) != (256, 4, 12):
                raise ValueError("Unexpected HC split for Cube prefill")
            projection = hc.input_mix_weight_down_block_inject
        controls[key] = _CubeControl(stack, key, projection, method_type, library)
    return controls


class _Recorder:
    """One live request on one TP rank; only an explicit control changes a projection."""

    def __init__(self, prompt, rank, pad_method=None, *, detailed=False, first_decode=False):
        self.pad_method = pad_method
        self.detailed = detailed
        self.first_decode = first_decode
        self.gates = {}
        self.padded = {}
        self.tree_calls = {}
        self.cube = {}
        self.ple_layers = set()
        self.prompt = list(prompt)
        self.rank = rank
        self.records = {}
        self.chunks = []
        self.layer = None
        self.reductions = 0
        self.complete = False
        self.projections = {}

    def _save(self, name, value):
        if self.complete:
            return
        key = f"{len(self.chunks) - 1}.{name}"
        if key in self.records:
            raise ValueError(f"Duplicate prefill boundary {key}")
        # Enqueue a snapshot before a later in-place update. Wait for CPU data only
        # after generate(), not on every layer before the next TP collective.
        self.records[key] = value.detach().clone()

    def _begin(self, _module, _args, kwargs):
        if self.complete:
            return
        if sum(self.chunks) >= len(self.prompt) + int(self.first_decode):
            raise ValueError("Missing projection after the final prompt row")
        self.chunks.append(kwargs["input_ids"].numel())
        if self.first_decode and self.chunks not in ([len(self.prompt)], [len(self.prompt), 1]):
            raise ValueError("Expected a whole prompt followed by one AR decode row")
        for key in ("input_ids", "positions", "query_start_loc", "ngram_context", "hidden_states"):
            if kwargs.get(key) is not None:
                self._save(key, kwargs[key])

    def _end(self, _module, args, scores):
        if self.complete or sum(self.chunks) < len(self.prompt):
            return
        self._save("head.input", args[1])
        if self.rank == 0:
            self._save("head.logits", scores)
        self.complete = not self.first_decode or len(self.chunks) == 2

    def _observe_ple(self, stack, ple, tag):
        # Ascend passes the logical [slot, window, channel] view here, after
        # canonicalizing the cache layout. The dispatcher mutates residual.
        dispatch = ple._short_conv_dilated_dispatch

        def observed(*, inputs, residual, outer_residual, metadata, conv_state, conv_weights):
            if (
                metadata.spec_sequence_masks is not None
                or metadata.num_prefills + metadata.num_decodes != 1
                or metadata.num_actual_tokens != len(inputs)
                or outer_residual is None
                or conv_state.ndim != 3
                or conv_state.shape[1:] != (ple.conv_state_len, inputs.shape[1])
            ):
                raise ValueError("Expected one unpadded non-speculative PLE request")
            initial = metadata.has_initial_states_p if metadata.num_prefills else metadata.has_initial_states_d
            slot = int(metadata.state_indices_tensor[0].item())
            if (
                not 0 < slot < len(conv_state)
                or initial is None
                or bool(initial[0].item()) != (len(self.chunks) > 1)
            ):
                raise ValueError("Unexpected PLE slot or initial history")
            self._save(tag + "gate", residual)
            self._save(tag + "conv_input", inputs)
            # Never inspect an unused slot or an uninitialized first-chunk history.
            if len(self.chunks) > 1:
                self._save(tag + "state_in", conv_state[slot])
            result = dispatch(
                inputs=inputs,
                residual=residual,
                outer_residual=outer_residual,
                metadata=metadata,
                conv_state=conv_state,
                conv_weights=conv_weights,
            )
            self._save(tag + "state_out", conv_state[slot])
            return result

        _override(stack, ple, "_short_conv_dilated_dispatch", observed)

    def _observe_hc(self, stack, hc, tag):
        # The merged projection includes unused alignment lanes. Only trace
        # the two slices actually consumed by SiLU and the next combine.
        down = hc.input_mix_weight_down_block_inject
        up = hc.input_mix_weight_up

        def split(_module, args, result):
            self._save(tag + "norm", args[0])
            low, injection, _ = result.split([hc.hc_lowrank, hc.hc_count, hc.pad_size], -1)
            self._save(tag + "down", low)
            self._save(tag + "inject", injection)

        def expand(_module, args, result):
            self._save(tag + "activated", args[0])
            self._save(tag + "gate", result)

        stack.enter_context(down.register_forward_hook(split))
        stack.enter_context(up.register_forward_hook(expand))

    def _observe_merge(self, stack, runner, tag):
        # FusedMoEFactory returns the runner itself. Its final custom op may
        # mutate states in place without calling device_communicator.all_reduce.
        shared = runner._maybe_reduce_shared_expert_output
        combine = runner._maybe_fused_muls_add
        reduce = runner._maybe_reduce_final_output

        def observe_shared(shared_output, *args, **kwargs):
            if shared_output is None:
                raise ValueError("Need a separate shared expert for the FP16 trace")
            self._save(tag + "shared.local", shared_output)
            return shared(shared_output, *args, **kwargs)

        def observe_combine(shared_output, fused_output, **kwargs):
            self._save(tag + "merge.shared", shared_output)
            self._save(tag + "merge.routed", fused_output)
            return combine(shared_output, fused_output, **kwargs)

        def observe_reduce(states, *args, **kwargs):
            self._save(tag + "merge.local", states)
            result = reduce(states, *args, **kwargs)
            self._save(tag + "merge.output", result)
            return result

        _override(stack, runner, "_maybe_reduce_shared_expert_output", observe_shared)
        _override(stack, runner, "_maybe_fused_muls_add", observe_combine)
        _override(stack, runner, "_maybe_reduce_final_output", observe_reduce)

    def _layer(self, stack, i, block):
        tag = f"layer.{i}."

        def start(_module, _args):
            self.layer = i
            self.reductions = 0

        def finish(_module, _args, output):
            self._save(tag + "residual", output[0])
            self._save(tag + "injection", output[2])
            self.layer = None

        def pre(module, label, kw=None):
            def observe(_module, args, kwargs):
                self._save(tag + label, args[0] if args else kwargs[kw])

            stack.enter_context(module.register_forward_pre_hook(observe, with_kwargs=True))

        def post(module, label):
            def observe(_module, _args, result):
                self._save(tag + label, result[0] if isinstance(result, tuple) else result)

            stack.enter_context(module.register_forward_hook(observe))

        stack.enter_context(block.register_forward_pre_hook(start))
        stack.enter_context(block.register_forward_hook(finish))
        if getattr(block, "ple", None) is not None:
            self.ple_layers.add(i)
            pre(block.ple, "ple.input", "hidden_states")
            post(block.ple.ple_embedding, "ple.embedding")
            pre(block.ple.kv_proj, "ple.kv_input")
            post(block.ple.kv_proj, "ple.kv")
            self._observe_ple(stack, block.ple, tag + "ple.")
            post(block.ple, "ple.output")
        if hasattr(block, "linear_attn"):
            attn = block.linear_attn
            projs = (
                ("in_proj_qkv", "in_proj_ba", "in_proj_z")
                if hasattr(attn, "in_proj_qkv")
                else ("in_proj_qkvz", "in_proj_ba")
            )
            output_proj = attn.out_proj
            if self.pad_method is not None:
                if "in_proj_qkvz" not in projs:
                    raise ValueError("The padding control requires a merged GDN QKVZ projection")
                self.padded[i] = []
                _pad_projection(stack, attn.in_proj_qkvz, self.pad_method, self.padded[i])
        else:
            attn, projs, output_proj = block.self_attn, ("qkv_proj",), block.self_attn.o_proj
        self.projections[i] = projs
        pre(attn, "attn.input", "hidden_states")
        for projection in projs:
            post(getattr(attn, projection), projection)
        pre(output_proj, "attn.core")
        post(attn, "attn.output")
        pre(block.mlp, "mlp.input")
        post(block.mlp, "mlp.output")
        if self.detailed:
            for branch in ("attn", "mlp"):
                self._observe_hc(stack, getattr(block, f"{branch}_hyper_connection"), tag + f"hc.{branch}.")
            expert = block.mlp.shared_expert
            pre(expert.gate_up_proj, "shared.input")
            post(expert.gate_up_proj, "shared.gate_up")
            pre(expert.down_proj, "shared.activated")
            post(expert.down_proj, "shared.down")
            post(block.mlp.shared_expert_gate, "shared.gate")
            self._observe_merge(stack, block.mlp.experts, tag)
        owner = _dispatch_owner(block.mlp)
        if owner is None:
            raise ValueError(f"No routed expert dispatcher in layer {i}")
        if self.first_decode:
            if __package__:
                from . import qwen4_first_decode as decode
            else:
                import qwen4_first_decode as decode

            self.gates[str(i)] = decode.attach(
                stack, block, lambda name, t: self._save(tag + name, t), _override, _digest
            )
        select = owner._select_experts
        apply = owner.quant_method.apply

        def router(*args, **kwargs):
            self._save(tag + "router.logits", kwargs["router_logits"])
            return select(*args, **kwargs)

        def experts(*args, **kwargs):
            self._save(tag + "experts.input", kwargs["x"])
            self._save(tag + "experts.ids", kwargs["topk_ids"])
            self._save(tag + "experts.weights", kwargs["topk_weights"])
            if self.first_decode:
                with decode.WeightCast(kwargs["topk_weights"], lambda t: self._save(tag + "experts.cast", t)):
                    result = apply(*args, **kwargs)
            else:
                result = apply(*args, **kwargs)
            self._save(tag + "experts.local", result.routed_out)
            return result

        _override(stack, owner, "_select_experts", router)
        _override(stack, owner.quant_method, "apply", experts)

    def attach(self, model, communicator):
        if model.model.use_hc_sequence_parallel or any(b.use_sequence_parallel for b in model.model.layers):
            raise ValueError("Prefill diagnostics require unsharded prompt rows")
        reduce = communicator.all_reduce

        def all_reduce(input_):
            if self.layer is None or self.complete:
                return reduce(input_)
            tag = f"layer.{self.layer}.tp.{self.reductions}"
            self.reductions += 1
            self._save(tag + ".input", input_)
            result = reduce(input_)
            self._save(tag + ".output", result)
            return result

        with ExitStack() as stack:
            stack.enter_context(model.model.layers[0].register_forward_pre_hook(self._begin, with_kwargs=True))
            for i, block in enumerate(model.model.layers):
                self._layer(stack, i, block)
            stack.enter_context(model.logits_processor.register_forward_hook(self._end))
            _override(stack, communicator, "all_reduce", all_reduce)
            return stack.pop_all()

    def collect(self, layers, tokens=None):
        history = self.prompt
        if self.first_decode:
            if not tokens or len(tokens) != 2 or self.chunks != [len(self.prompt), 1]:
                raise ValueError("Expected two greedy predictions across prefill and decode")
            history = [*self.prompt, tokens[0]]
        if not self.complete or not self.chunks or sum(self.chunks) != len(history) or min(self.chunks) < 1:
            raise ValueError("Incomplete or padded prefill")
        if self.pad_method is not None and (not self.padded or any(v != self.chunks for v in self.padded.values())):
            raise ValueError("Incomplete padded projection coverage")
        if any(sizes != self.chunks for sizes in self.tree_calls.values()):
            raise ValueError("Incomplete tree projection coverage")
        records = {key: value.cpu().contiguous() for key, value in self.records.items()}
        first = 0
        for chunk, size in enumerate(self.chunks):
            ids = records[f"{chunk}.input_ids"]
            positions = records[f"{chunk}.positions"]
            if ids.flatten().tolist() != history[first : first + size]:
                raise ValueError("Unexpected prefill token history")
            if self.first_decode and not self.rank:
                scores = records[f"{chunk}.head.logits"]
                if scores.ndim != 2 or len(scores) != 1 or scores.argmax(-1).item() != tokens[chunk]:
                    raise ValueError("Greedy token disagrees with recorded scores")
            expected = torch.arange(first, first + size, device="cpu")
            if positions.shape not in ((size,), (1, size), (3, size)) or not torch.equal(
                positions, expected.expand_as(positions)
            ):
                raise ValueError("Unexpected prefill positions")
            for i in range(layers):
                for field in (
                    *(f"ple.{name}" for name in _PLE_ROWS if i in self.ple_layers),
                    *(_HC_ROWS if self.detailed else ()),
                    *(_MOE_ROWS if self.detailed else ()),
                    "attn.input",
                    *self.projections[i],
                    "attn.core",
                    "attn.output",
                    "mlp.input",
                    "router.logits",
                    "experts.input",
                    "experts.weights",
                    "experts.ids",
                    "experts.local",
                    "mlp.output",
                    "residual",
                    "injection",
                ):
                    key = f"{chunk}.layer.{i}.{field}"
                    if key not in records or records[key].shape[0] != size:
                        raise ValueError(f"Missing or partial prefill boundary {key}")
                if i in self.ple_layers:
                    _check_ple_history(records, chunk, i)
            first += size
        return records


def _check_ple_history(records, chunk, layer):
    prefix = f"{chunk}.layer.{layer}.ple."
    state = records[prefix + "state_out"]
    history = torch.zeros_like(state)
    if chunk:
        history = records[prefix + "state_in"]
        previous = records[f"{chunk - 1}.layer.{layer}.ple.state_out"]
        if history.dtype != previous.dtype or not torch.equal(history, previous):
            raise ValueError(f"PLE history discontinuity at {prefix}")
    rows = records[prefix + "conv_input"].to(state.dtype)
    expected = torch.cat((history, rows))[-len(state) :]
    if state.dtype != history.dtype or not torch.equal(state, expected):
        raise ValueError(f"Unexpected PLE state write at {prefix}")


class PrefillWorker:
    """Offline worker extension; each rank retains its own first request in host memory."""

    def start_qwen4_prefill(
        self,
        prompt,
        pad_qkvz=False,
        tree=None,
        cube=None,
        qsa=False,
        cube_layers=4,
        cube_ba=False,
        first_decode=False,
    ):
        from vllm.distributed import get_tp_group

        if getattr(self, "_prefill_hooks", None) is not None:
            raise RuntimeError("Prefill observer already installed")
        if tree is not None and not pad_qkvz:
            raise ValueError("Tree control requires the QKVZ padding baseline")
        if cube is not None and (pad_qkvz or tree is not None or not 1 <= len(prompt) <= 16):
            raise ValueError("Cube requires unpadded prefill without other controls")
        if (qsa or cube_ba or cube_layers != 4) and not cube:
            raise ValueError("QSA and projection scope controls require Cube prefill")
        if first_decode and (not cube or cube_layers != 40 or not cube_ba or qsa or len(prompt) != 5):
            raise ValueError("First decode requires the full 190-site Cube scope and a five-token prompt")
        model = self.model_runner.get_model()
        if len(model.model.layers) != 40:
            raise ValueError("Expected 40 target layers")
        method = None
        if pad_qkvz or cube is not None:
            from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

            method = AscendUnquantizedLinearMethod
        recorder = _Recorder(
            prompt, self.rank, method if pad_qkvz else None, detailed=True, first_decode=first_decode
        )
        with recorder.attach(model, get_tp_group().device_communicator) as hooks:
            if recorder.ple_layers != {1}:
                raise ValueError("Expected the Qwen4-35B-A3B PLE at layer 1")
            if tree is not None:
                recorder.tree_calls = _install_tree(hooks, model.model.layers, method, tree)
            if cube is not None:
                recorder.cube = _install_cube(
                    hooks, model.model.layers, method, cube, cube_layers=cube_layers, cube_ba=cube_ba
                )
            if qsa:
                if __package__:
                    from . import qsa_control_910a
                else:
                    import qsa_control_910a

                qsa_control_910a.observe(hooks, model.model.layers[3].self_attn, recorder._save, _override)
                recorder.qsa_check = qsa_control_910a.operands
            self._prefill_hooks = hooks.pop_all()
        self._prefill_recorder = recorder

    def finish_qwen4_prefill(self, destination=None, tokens=None):
        if getattr(self, "_prefill_hooks", None) is None:
            if destination is not None:
                raise RuntimeError("Missing prefill observer")
            return
        hooks, self._prefill_hooks = self._prefill_hooks, None
        recorder, self._prefill_recorder = self._prefill_recorder, None
        hooks.close()
        if destination is None:
            return
        current = recorder.collect(40, tokens)
        if recorder.first_decode:
            if __package__:
                from .qwen4_first_decode import check_layer
            else:
                from qwen4_first_decode import check_layer

            for layer in range(40):
                check_layer(current, layer, recorder.chunks, _digest)
            gate_sources = {key: check() for key, check in recorder.gates.items()}
        if hasattr(recorder, "qsa_check"):
            for chunk, n in enumerate(recorder.chunks):
                recorder.qsa_check(current, n, chunk)
        cube = {name: site.verify(current, recorder.chunks) for name, site in recorder.cube.items()}
        reference = getattr(self, "_prefill_baseline", None)
        rows = compare(current, reference)
        if reference is None:
            self._prefill_baseline = current
        path = Path(destination) / f"rank-{self.rank}.json"
        with path.open("x") as out:
            report = {"rank": self.rank, "chunks": recorder.chunks, "rows": rows, "padded_qkvz": recorder.padded}
            if recorder.tree_calls:
                report["tree_calls"] = recorder.tree_calls
            if cube:
                report["cube"] = cube
            if recorder.first_decode:
                report["decode"] = {"tokens": tokens, "gate_sources": gate_sources}
            json.dump(report, out, allow_nan=False)

    def destroy_worker_extension(self):
        self.finish_qwen4_prefill()

    def check_frozen_ple(self):
        if getattr(self, "_prefill_hooks", None) is not None or not getattr(self, "_prefill_baseline", None):
            raise RuntimeError("PLE requires a completed first decode and no active hooks")
        if __package__:
            from .qwen4_first_decode import replay_ple
        else:
            from qwen4_first_decode import replay_ple
        from vllm_ascend.models.qwen4_exp import ple_ops_910a

        ple = self.model_runner.get_model().model.layers[1].ple
        return self.rank, replay_ple(ple, self._prefill_baseline, ple_ops_910a, _digest)

    def check_frozen_qsa(self):
        if getattr(self, "_prefill_hooks", None) is not None or not getattr(self, "_prefill_baseline", None):
            raise RuntimeError("QSA requires a completed baseline and no active hooks")
        if __package__:
            from .qsa_control_910a import replay
        else:
            from qsa_control_910a import replay

        attn = self.model_runner.get_model().model.layers[3].self_attn
        return self.rank, replay(attn, self._prefill_baseline)

    def check_frozen_projections(self, fixed_k=False):
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        if getattr(self, "_prefill_hooks", None) is not None or not getattr(self, "_prefill_baseline", None):
            raise RuntimeError("Frozen projections require a completed baseline and no active hooks")
        layers = self.model_runner.get_model().model.layers
        return self.rank, _frozen_sites(
            layers, self._prefill_baseline, AscendUnquantizedLinearMethod, fixed_k=fixed_k
        )

    def check_short_cube(self, library, scale_hc=False, band_hc=False):
        if getattr(self, "_prefill_hooks", None) is not None or not getattr(self, "_prefill_baseline", None):
            raise RuntimeError("Short Cube controls require a completed baseline and no active hooks")
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        if __package__:
            from .probe_short_projection_910a import frozen_sites
        else:
            from probe_short_projection_910a import frozen_sites

        layers = self.model_runner.get_model().model.layers
        return self.rank, frozen_sites(
            layers,
            self._prefill_baseline,
            AscendUnquantizedLinearMethod,
            library,
            scale_hc=scale_hc,
            band_hc=band_hc,
        )


def _frozen_sites(layers, values, method_type, *, fixed_k=False):
    if __package__:
        from .probe_projection_910a import frozen_projection
    else:
        from probe_projection_910a import frozen_projection

    result = {}
    for i in (0, 1):
        tag = f"0.layer.{i}.shared."
        projection = layers[i].mlp.shared_expert.gate_up_proj
        if projection.weight.shape != (128, 2048) or projection.tp_size != 8:
            raise ValueError("Expected the TP8 shared gate/up shard")
        result[tag + "gate_up"] = frozen_projection(
            projection, method_type, values[tag + "input"], values[tag + "gate_up"], fixed_k=fixed_k
        )
    tag = "0.layer.2.hc.attn."
    hc = layers[2].attn_hyper_connection
    down = hc.input_mix_weight_down_block_inject
    if (
        down.tp_size != 1
        or down.weight.shape != (272, 8192)
        or (hc.hc_lowrank, hc.hc_count, hc.pad_size) != (256, 4, 12)
    ):
        raise ValueError("Expected the replicated HC down/inject projection")
    observed = torch.cat((values[tag + "down"], values[tag + "inject"]), -1)
    result[tag + "down_inject"] = frozen_projection(
        down, method_type, values[tag + "norm"], observed, padding=hc.pad_size, split=hc.hc_lowrank, fixed_k=fixed_k
    )
    return result


def summarize_ranks(
    path, tp, *, baseline, pad_qkvz=False, tree=None, cube=False, cube_layers=4, cube_ba=False, first_decode=False
):
    """Require the same observation sites on every rank before ordering differences."""
    reports = [json.loads((path / f"rank-{r}.json").read_text()) for r in range(tp)]
    chunks = reports[0]["chunks"]
    padded = reports[0].get("padded_qkvz", {})
    if pad_qkvz:
        if tp != 8 or set(padded) != _GDN_LAYERS or any(v != chunks for v in padded.values()):
            raise ValueError("Expected all 30 TP8 GDN projections to process each chunk")
    elif padded:
        raise ValueError("Unexpected QKVZ padding in the baseline")
    if tree is not None and not pad_qkvz:
        raise ValueError("Tree control requires padded QKVZ")
    expected_tree = {} if tree is None else dict.fromkeys(_tree_sites(tree), chunks)
    if cube and (tp != 8 or pad_qkvz or tree is not None or not chunks or min(chunks) < 1 or sum(chunks) > 16):
        raise ValueError("Expected isolated TP8 Cube prefill")
    if not cube and (cube_ba or cube_layers != 4):
        raise ValueError("Projection scope requires Cube prefill")
    expected_cube = _cube_sites(cube_layers, cube_ba) if cube else set()
    decode = reports[0].get("decode")
    if first_decode:
        if (
            not decode
            or chunks != [5, 1]
            or len(expected_cube) != 190
            or set(decode["gate_sources"]) != {str(i) for i in range(40)}
            or len(decode["tokens"]) != 2
            or any(type(t) is not int or not 0 <= t < 248320 for t in decode["tokens"])
        ):
            raise ValueError("Invalid first decode coverage")
    elif decode is not None:
        raise ValueError("Unexpected first decode report")
    cube_sources = {}
    first, shared, first_route = None, None, None
    first_set_change = None
    changes = reductions = 0
    common = []
    replicated = (
        ".input_ids",
        ".positions",
        ".ngram_context",
        ".query_start_loc",
        ".hidden_states",
        *(f".ple.{name}" for name in _PLE_ROWS),
        ".ple.state_in",
        ".ple.state_out",
        *(f".{name}" for name in _HC_ROWS),
        ".shared.input",
        ".shared.gate",
        ".merge.output",
        ".attn.input",
        ".attn.output",
        ".mlp.input",
        ".mlp.output",
        ".gate.input",
        ".gate.raw",
        ".experts.cast",
        ".router.logits",
        ".experts.input",
        ".experts.ids",
        ".experts.weights",
        ".residual",
        ".injection",
        ".head.input",
    )
    for rank, report in enumerate(reports):
        if report.get("decode") != decode:
            raise ValueError("Different gate weights or predictions across ranks")
        if report["rank"] != rank or chunks != report["chunks"]:
            raise ValueError("Inconsistent prefill ranks or chunks")
        if report.get("padded_qkvz", {}) != padded:
            raise ValueError("Inconsistent QKVZ padding across ranks")
        if report.get("tree_calls", {}) != expected_tree:
            raise ValueError("Inconsistent tree projection coverage across ranks")
        controls = report.get("cube", {})
        if set(controls) != expected_cube:
            raise ValueError("Inconsistent Cube projection coverage across ranks")
        for name, stats in controls.items():
            if (
                stats["calls"] != chunks
                or stats["split"] != ([69] if name == "3.mlp" else [])
                or len(stats["max_abs_to_fp64"]) != len(chunks)
                or not all(0 <= x < float("inf") for x in stats["max_abs_to_fp64"])
            ):
                raise ValueError(f"Invalid Cube projection checks at {name}")
            if (
                name.endswith((".attn", ".mlp"))
                and cube_sources.setdefault(name, stats["source"]) != stats["source"]
            ):
                raise ValueError(f"Inconsistent replicated Cube weights at {name}")
        rows = report["rows"]
        if not rows or any(("baseline_digest" in row) == baseline for row in rows):
            raise ValueError("Unexpected comparison mode")
        if rank == 0 and not rows[-1]["name"].endswith(".head.logits"):
            raise ValueError("Missing driver logits")
        heads = [r["name"] for r in rows if r["name"].endswith(".head.logits")]
        if first_decode and heads != ([] if rank else ["0.head.logits", "1.head.logits"]):
            raise ValueError("Missing or extra first decode logits")
        common.append(iter(rows))
    first_decode_change = None
    for driver in common[0]:
        if driver["name"].endswith(".head.logits"):
            group = [driver]
        else:
            group = [driver, *(next(it, None) for it in common[1:])]
            if None in group:
                raise ValueError("Incomplete prefill observation order across ranks")
        name = group[0]["name"]
        if any(row["name"] != name for row in group):
            raise ValueError("Inconsistent prefill observation order across ranks")
        if ".tp." in name and name.endswith(".output"):
            reductions += 1
        if name.endswith(replicated) or (".tp." in name and name.endswith(".output")):
            if shared is None and len({row["digest"] for row in group}) != 1:
                shared = name
        differing = [r for r, row in enumerate(group) if row.get("changed")]
        if differing:
            changes += 1
            if first is None:
                first = {"ranks": differing, **group[differing[0]]}
            if first_decode and name.startswith("1.") and first_decode_change is None:
                first_decode_change = {"ranks": differing, **group[differing[0]]}
            if first_route is None and name.endswith(".experts.ids"):
                first_route = name
            if first_set_change is None and any(row.get("rerouted_rows") for row in group):
                first_set_change = name
    if any(next(it, None) is not None for it in common[1:]):
        raise ValueError("Extra prefill observations on non-driver ranks")
    logits = reports[0]["rows"][-1]
    extra = {}
    if first_decode:
        prefill = next(r for r in reports[0]["rows"] if r["name"] == "0.head.logits")
        extra = dict(
            tokens=decode["tokens"],
            prefill_logits_max_abs=prefill.get("max_abs", 0),
            first_decode=first_decode_change,
        )
    return {
        **extra,
        "chunks": chunks,
        "padded_qkvz_layers": len(padded),
        **({"tree": tree, "tree_sites": len(expected_tree)} if tree else {}),
        **({"cube_sites": len(expected_cube)} if cube else {}),
        "reductions": reductions,
        "changed_sites": changes,
        "first": first,
        "first_route": first_route,
        "first_set_change": first_set_change,
        "first_rank_disagreement": shared,
        "logits_max_abs": logits.get("max_abs", 0),
    }
