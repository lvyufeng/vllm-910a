"""Local-only observer for the single-request Qwen4 eager correctness probe.

Use only with the offline `LLM` probe, not as a server worker extension. Hooks
introduce host synchronization; do not use instrumented runs for throughput.
"""

import cProfile
import pstats
import time
from collections import defaultdict
from pathlib import Path

import torch

ROUTE_PREFIX = "route."
ROUTE_FIELDS = ("ids", "threshold_gap")


def route_key(layer, field):
    """Return the trace key for one per-layer, last-row routing diagnostic."""
    if field not in ROUTE_FIELDS:
        raise ValueError(f"unknown route field {field!r}")
    return f"{ROUTE_PREFIX}{layer}.{field}"


def _route_meta(mlp):
    """Read the known Qwen4/Qwen3Next router shape hints (no route inference)."""
    experts = getattr(mlp, "experts", None)
    routed_experts = getattr(experts, "routed_experts", None) if experts is not None else None
    router = getattr(experts, "router", None) if experts is not None else None
    objects = [mlp, experts, routed_experts, router]
    for obj in (mlp, experts, routed_experts, router):
        if obj is not None and getattr(obj, "moe_config", None) is not None:
            objects.append(obj.moe_config)
            break
    top_k = None
    for obj in objects:
        if obj is not None and getattr(obj, "top_k", None) is not None:
            top_k = int(obj.top_k)
            break
    num_experts = None
    for obj in objects:
        if obj is None:
            continue
        for name in ("num_experts", "n_routed_experts", "global_num_experts"):
            value = getattr(obj, name, None)
            if value is not None:
                num_experts = int(value)
                break
        if num_experts is not None:
            break
    return top_k, num_experts


def _dispatch_owner(mlp):
    """Find the object whose _select_experts return value is actually dispatched."""
    experts = getattr(mlp, "experts", None)
    routed_experts = getattr(experts, "routed_experts", None) if experts is not None else None
    for owner in (routed_experts, experts):
        if owner is not None and callable(getattr(owner, "_select_experts", None)):
            return owner
    return None


def _threshold_gap(row_scores, ids):
    """Smallest selected score minus the largest unselected score (CPU float)."""
    scores = row_scores.detach().reshape(-1).float().cpu()
    ids = ids.detach().reshape(-1).long().cpu()
    n, k = scores.numel(), ids.numel()
    if k == 0 or k >= n or int(ids.min()) < 0 or int(ids.max()) >= n:
        return float("inf")
    if torch.unique(ids).numel() != k:
        return float("nan")
    mask = torch.zeros(n, dtype=torch.bool, device="cpu")
    mask[ids] = True
    selected, unselected = scores[mask], scores[~mask]
    return float((selected.min() - unselected.max()).item())


class _RouteRecorder:
    """Capture the routing selected by the actual MoE forward, not re-inferred."""

    def __init__(self, trace):
        self.trace = trace
        self.meta = {}
        self.hooks = []
        self.dispatch = []
        self.active = []
        self.pending = {}
        self.saved = None
        self.closed = False

    def attach(self, index, mlp):
        meta = _route_meta(mlp)
        owner = _dispatch_owner(mlp)
        if meta == (None, None) and owner is None:
            return
        self.meta[index] = meta
        self.hooks.append(mlp.register_forward_pre_hook(lambda _m, _a, i=index: self._enter(i)))
        # Restore the process-wide functions even if the MoE forward raises
        # before the client can collect its trace via the second RPC.
        self.hooks.append(
            mlp.register_forward_hook(lambda _m, _a, out, i=index: self._exit(i, out), always_call=True)
        )
        if owner is not None:
            self._wrap_dispatch(index, owner)

    def _wrap_dispatch(self, index, owner):
        original = owner._select_experts
        had_instance = "_select_experts" in owner.__dict__
        saved_instance = owner.__dict__.get("_select_experts")

        def wrapped(*args, _original=original, _layer=index, **kwargs):
            result = _original(*args, **kwargs)
            if not self.closed and self.active and self.active[-1] == _layer:
                self._observe_dispatch(result)
            return result

        owner._select_experts = wrapped
        self.dispatch.append((owner, had_instance, saved_instance))

    def _observe_dispatch(self, result):
        if not isinstance(result, (tuple, list)) or len(result) < 2:
            return
        indices = result[1]
        if not torch.is_tensor(indices) or indices.ndim < 1:
            return
        row = indices.detach().reshape(-1, indices.shape[-1])[-1].long().cpu()
        self.pending[self.active[-1]]["dispatch"] = row.clone()

    def _observe_topk(self, scores, k, result):
        if self.closed or not self.active:
            return
        if not torch.is_tensor(scores) or scores.ndim < 2:
            return
        indices = result[1]
        layer = self.active[-1]
        top_k, num_experts = self.meta.get(layer, (None, None))
        if top_k is not None and indices.shape[-1] != top_k:
            return
        if num_experts is not None and scores.shape[-1] != num_experts:
            return
        if k is not None and int(k) != indices.shape[-1]:
            return
        row_scores = scores.detach().reshape(-1, scores.shape[-1])[-1]
        row_ids = indices.detach().reshape(-1, indices.shape[-1])[-1].long().cpu()
        self.pending[layer]["topk"] = (row_ids.clone(), _threshold_gap(row_scores, row_ids))

    def _install_topk(self):
        if self.saved is not None:
            return
        original_fn, original_method = torch.topk, torch.Tensor.topk

        def topk_fn(input, *args, **kwargs):
            output = original_fn(input, *args, **kwargs)
            self._observe_topk(input, kwargs.get("k", args[0] if args else None), output)
            return output

        def topk_method(tensor, *args, **kwargs):
            output = original_method(tensor, *args, **kwargs)
            self._observe_topk(tensor, kwargs.get("k", args[0] if args else None), output)
            return output

        self.saved = (original_fn, original_method)
        torch.topk, torch.Tensor.topk = topk_fn, topk_method

    def _restore_topk(self):
        if self.saved is not None:
            torch.topk, torch.Tensor.topk = self.saved
            self.saved = None

    def _enter(self, index):
        self.active.append(index)
        self.pending[index] = {}
        self._install_topk()

    def _exit(self, index, output):
        if not self.active:
            return
        try:
            self.active.pop()
            pending = self.pending.pop(index, {})
            if output is None:
                return
            topk, dispatched = pending.get("topk"), pending.get("dispatch")
            if topk is None and dispatched is None:
                raise RuntimeError(f"MoE routing was not observed for layer {index}; refusing to infer routes")
            ids = dispatched if dispatched is not None else topk[0]
            gap = float("nan")
            if topk is not None and (dispatched is None or torch.equal(dispatched, topk[0])):
                gap = topk[1]
            self.trace.setdefault(route_key(index, "ids"), []).append(ids)
            self.trace.setdefault(route_key(index, "threshold_gap"), []).append(
                torch.tensor([gap], dtype=torch.float32, device="cpu")
            )
        finally:
            if not self.active:
                self._restore_topk()

    def remove(self):
        if self.closed:
            return
        self.closed = True
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        for owner, had_instance, saved_instance in reversed(self.dispatch):
            if had_instance:
                owner._select_experts = saved_instance
            else:
                delattr(owner, "_select_experts")
        self.dispatch.clear()
        self._restore_topk()
        self.active.clear()
        self.pending.clear()


def record_layers(model, trace, capture_routes=True):
    """Observe residual/MLP outputs and, when enabled, actual MoE routing."""
    handles = []
    recorder = _RouteRecorder(trace) if capture_routes else None
    for i, layer in enumerate(model.model.layers):

        def observe(_layer, _inputs, outputs, index=i):
            for name, tensor in zip(("residual", "mlp"), outputs[:2], strict=True):
                trace[f"layer.{index}.{name}"].append(tensor[-1].detach().cpu().clone())

        handles.append(layer.register_forward_hook(observe))
        if recorder is not None:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                recorder.attach(i, mlp)
    if recorder is not None and recorder.meta:
        handles.append(recorder)
    return handles


class ProbeWorker:
    """vLLM worker extension; rank zero observes the gathered, unmasked logits."""

    def start_qwen4_trace(self):
        if self.rank != 0:
            return
        model = self.get_model()
        if getattr(model.model, "use_hc_sequence_parallel", False):
            raise ValueError("Layer trace requires unsharded token rows")
        trace = self._probe_trace = defaultdict(list)
        self._probe_stats = []
        self._probe_hooks = record_layers(model, trace)

        def begin(_module, _args, kwargs):
            ids = kwargs["input_ids"]
            trace["inputs"].append(ids.detach().cpu().long().flatten().clone())
            self._probe_clock = time.perf_counter()
            self._probe_profile = cProfile.Profile()
            self._probe_profile.enable()

        def end(_module, _args, output):
            self._probe_profile.disable()
            self._probe_stats.append(self._probe_profile)
            trace["logits"].append(output[-1].detach().cpu().float().clone())
            elapsed = time.perf_counter() - self._probe_clock
            print(f"TRACE_STEP step={len(trace['logits'])} time_to_logits_s={elapsed:.3f}", flush=True)

        # The backbone wrapper can bypass nn.Module.__call__ in eager mode.
        # The first decoder layer receives the token IDs by keyword.
        self._probe_hooks.append(model.model.layers[0].register_forward_pre_hook(begin, with_kwargs=True))
        self._probe_hooks.append(model.logits_processor.register_forward_hook(end))

    def finish_qwen4_trace(self, destination, prompt, tokens):
        if self.rank != 0:
            return
        from safetensors.torch import save_file

        for handle in self._probe_hooks:
            handle.remove()
        trace = self._probe_trace
        path = Path(destination)
        with path.with_suffix(".profile.txt").open("x") as report:
            for i, profile in enumerate(self._probe_stats):
                print(f"Step {i}", file=report)
                stats = pstats.Stats(profile, stream=report)
                stats.sort_stats("time").print_stats(25)
                stats.sort_stats("cumulative").print_stats(45)
        steps = len(tokens)
        if len(trace["logits"]) != steps or any(len(rows) != steps for rows in trace.values()):
            raise ValueError(f"Expected {steps} forward passes, got {[(k, len(v)) for k, v in trace.items()]}")
        inputs = torch.cat(trace.pop("inputs"))
        if inputs.tolist() != [*prompt, *tokens[:-1]]:
            raise ValueError(f"Unexpected token history or padding: {inputs.tolist()}")
        data = {name: torch.stack(rows) for name, rows in trace.items()}
        data["input_ids"] = inputs
        data["prompt_length"] = torch.tensor(len(prompt), device="cpu")
        data["tokens"] = torch.tensor(tokens, device="cpu")
        save_file(data, path)
        trace.clear()
        self._probe_stats.clear()
        self._probe_hooks.clear()
