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


class _Recorder:
    """One live request on one TP rank; only an explicit control changes a projection."""

    def __init__(self, prompt, rank, pad_method=None):
        self.pad_method = pad_method
        self.padded = {}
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
        if sum(self.chunks) >= len(self.prompt):
            raise ValueError("Missing projection after the final prompt row")
        self.chunks.append(kwargs["input_ids"].numel())
        for key in ("input_ids", "positions", "query_start_loc", "ngram_context", "hidden_states"):
            if kwargs.get(key) is not None:
                self._save(key, kwargs[key])

    def _end(self, _module, args, scores):
        if self.complete or sum(self.chunks) < len(self.prompt):
            return
        self._save("head.input", args[1])
        if self.rank == 0:
            self._save("head.logits", scores)
        self.complete = True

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
            if not 0 < slot < len(conv_state) or initial is None or bool(initial[0].item()) != (len(self.chunks) > 1):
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
        owner = _dispatch_owner(block.mlp)
        if owner is None:
            raise ValueError(f"No routed expert dispatcher in layer {i}")
        select = owner._select_experts
        apply = owner.quant_method.apply

        def router(*args, **kwargs):
            self._save(tag + "router.logits", kwargs["router_logits"])
            return select(*args, **kwargs)

        def experts(*args, **kwargs):
            self._save(tag + "experts.input", kwargs["x"])
            self._save(tag + "experts.ids", kwargs["topk_ids"])
            self._save(tag + "experts.weights", kwargs["topk_weights"])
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

    def collect(self, layers):
        if not self.complete or not self.chunks or sum(self.chunks) != len(self.prompt) or min(self.chunks) < 1:
            raise ValueError("Incomplete or padded prefill")
        if self.pad_method is not None and (not self.padded or any(v != self.chunks for v in self.padded.values())):
            raise ValueError("Incomplete padded projection coverage")
        records = {key: value.cpu().contiguous() for key, value in self.records.items()}
        first = 0
        for chunk, size in enumerate(self.chunks):
            ids = records[f"{chunk}.input_ids"]
            positions = records[f"{chunk}.positions"]
            if ids.flatten().tolist() != self.prompt[first : first + size]:
                raise ValueError("Unexpected prefill token history")
            expected = torch.arange(first, first + size, device="cpu")
            if positions.shape not in ((size,), (1, size), (3, size)) or not torch.equal(
                positions, expected.expand_as(positions)
            ):
                raise ValueError("Unexpected prefill positions")
            for i in range(layers):
                for field in (
                    *(f"ple.{name}" for name in _PLE_ROWS if i in self.ple_layers),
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

    def start_qwen4_prefill(self, prompt, pad_qkvz=False):
        from vllm.distributed import get_tp_group

        if getattr(self, "_prefill_hooks", None) is not None:
            raise RuntimeError("Prefill observer already installed")
        model = self.model_runner.get_model()
        if len(model.model.layers) != 40:
            raise ValueError("Expected 40 target layers")
        method = None
        if pad_qkvz:
            from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

            method = AscendUnquantizedLinearMethod
        recorder = _Recorder(prompt, self.rank, method)
        with recorder.attach(model, get_tp_group().device_communicator) as hooks:
            if recorder.ple_layers != {1}:
                raise ValueError("Expected the Qwen4-35B-A3B PLE at layer 1")
            self._prefill_hooks = hooks.pop_all()
        self._prefill_recorder = recorder

    def finish_qwen4_prefill(self, destination=None):
        hooks, self._prefill_hooks = self._prefill_hooks, None
        recorder, self._prefill_recorder = self._prefill_recorder, None
        hooks.close()
        if destination is None:
            return
        current = recorder.collect(40)
        reference = getattr(self, "_prefill_baseline", None)
        rows = compare(current, reference)
        if reference is None:
            self._prefill_baseline = current
        path = Path(destination) / f"rank-{self.rank}.json"
        with path.open("x") as out:
            report = {"rank": self.rank, "chunks": recorder.chunks, "rows": rows, "padded_qkvz": recorder.padded}
            json.dump(report, out, allow_nan=False)


def summarize_ranks(path, tp, *, baseline, pad_qkvz=False):
    """Require the same observation sites on every rank before ordering differences."""
    reports = [json.loads((path / f"rank-{r}.json").read_text()) for r in range(tp)]
    chunks = reports[0]["chunks"]
    padded = reports[0].get("padded_qkvz", {})
    if pad_qkvz:
        if tp != 8 or set(padded) != _GDN_LAYERS or any(v != chunks for v in padded.values()):
            raise ValueError("Expected all 30 TP8 GDN projections to process each chunk")
    elif padded:
        raise ValueError("Unexpected QKVZ padding in the baseline")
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
        ".attn.input",
        ".attn.output",
        ".mlp.input",
        ".mlp.output",
        ".router.logits",
        ".experts.input",
        ".experts.ids",
        ".experts.weights",
        ".residual",
        ".injection",
        ".head.input",
    )
    for rank, report in enumerate(reports):
        if report["rank"] != rank or chunks != report["chunks"]:
            raise ValueError("Inconsistent prefill ranks or chunks")
        if report.get("padded_qkvz", {}) != padded:
            raise ValueError("Inconsistent QKVZ padding across ranks")
        rows = report["rows"]
        if not rows or any(("baseline_digest" in row) == baseline for row in rows):
            raise ValueError("Unexpected comparison mode")
        if rank == 0 and not rows[-1]["name"].endswith(".head.logits"):
            raise ValueError("Missing driver logits")
        common.append(rows[:-1] if rank == 0 else rows)
    for group in zip(*common, strict=True):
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
            if first_route is None and name.endswith(".experts.ids"):
                first_route = name
            if first_set_change is None and any(row.get("rerouted_rows") for row in group):
                first_set_change = name
    logits = reports[0]["rows"][-1]
    if logits.get("changed"):
        changes += 1
        if first is None:
            first = {"ranks": [0], **logits}
    return {
        "chunks": chunks,
        "padded_qkvz_layers": len(padded),
        "reductions": reductions,
        "changed_sites": changes,
        "first": first,
        "first_route": first_route,
        "first_set_change": first_set_change,
        "first_rank_disagreement": shared,
        "logits_max_abs": logits.get("max_abs", 0),
    }
