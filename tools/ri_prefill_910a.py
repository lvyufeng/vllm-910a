# SPDX-License-Identifier: Apache-2.0
"""Read-only shape drift diagnostic for Qwen4 GDN/QSA prompt projections (vLLM 0.36).

For each eligible single-request genuine prefill projection call on an already
instantiated projection, the original projection runs first and its result is
kept and returned untouched. The frozen input is then evaluated on the same
row count and on the padded 16-row shape: four calls per shape, including the
first original result as the first natural-shape sample. Nothing is substituted
or fed back into the model, and no metadata, cache, weight or class is changed.
All comparisons happen on CPU over the valid rows with finite checks and exact
``torch.equal``; only aggregate integer/float counters are retained. This
module installs nothing on import and records no graph.
"""

from __future__ import annotations

import torch

# (kind, owner attribute on the decoder layer, projection attribute on owner)
_KINDS = (
    ("gdn_qkvz", "linear_attn", "in_proj_qkvz"),
    ("gdn_ba", "linear_attn", "in_proj_ba"),
    ("qsa_qkv", "self_attn", "qkv_proj"),
)
_MAX_ROWS = 16
_SPEC_FIELDS = (
    "num_spec_decodes",
    "num_spec_decode_tokens",
    "spec_token_indx",
    "spec_sequence_masks",
    "spec_state_indices_tensor",
    "spec_query_start_loc",
    "non_spec_token_indx",
    "checkpoint",
    "flashinfer_checkpoint_plan",
    "prefill_checkpoint",
    "aiter_checkpoint_chunk_indices",
    "pcp_local_idx",
    "pcp_scatter_idx",
    "pcp_scatter_mask",
)


def _override(stack, instance, name, replacement):
    if name in vars(instance):
        raise ValueError(f"Refusing to replace an existing instance override: {name}")
    setattr(instance, name, replacement)
    stack.callback(delattr, instance, name)


def _ctx():
    from vllm.forward_context import get_forward_context

    try:
        return get_forward_context()
    except AssertionError:
        return None


def _plain_tensor(value):
    """Plain strided tensor, not a subclass (fake/symbolic) and not autograd."""
    return type(value) is torch.Tensor and value.layout == torch.strided and not value.requires_grad


def _as_list(value):
    if value is None:
        return None
    try:
        return value.tolist() if hasattr(value, "tolist") else list(value)
    except Exception:
        return None


def _all_false(value):
    if isinstance(value, bool):
        return not value
    items = _as_list(value)
    return items == [False]


def _single_query(value, rows):
    items = _as_list(value)
    return items is not None and items == [0, rows]


def _spec_free(metadata):
    for name in _SPEC_FIELDS:
        value = getattr(metadata, name, None)
        if value is None:
            continue
        if isinstance(value, int) and value == 0:
            continue
        return False
    return True


def _gdn_eligible(metadata, rows):
    """One unpadded, non-speculative single-request GDN prefill."""
    if not _spec_free(metadata):
        return False
    if getattr(metadata, "num_decodes", 0) or getattr(metadata, "num_decode_tokens", 0):
        return False
    if getattr(metadata, "num_prefills", None) != 1:
        return False
    if getattr(metadata, "num_prefill_tokens", None) != rows:
        return False
    if getattr(metadata, "num_actual_tokens", None) != rows:
        return False
    if not _single_query(getattr(metadata, "prefill_query_start_loc", None), rows):
        return False
    non_spec = getattr(metadata, "non_spec_query_start_loc", None)
    if non_spec is not None and not _single_query(non_spec, rows):
        return False
    indices = _as_list(getattr(metadata, "prefill_state_indices", None))
    if indices is None or len(indices) != 1:
        return False
    # Chunked prefills and prefix-cache continuations start with history.
    if not _all_false(getattr(metadata, "prefill_has_initial_state", None)):
        return False
    initial = getattr(metadata, "has_initial_state", None)
    if initial is not None and not _all_false(initial):
        return False
    return True


def _qsa_eligible(main_metadata, index_metadata, rows):
    """One unpadded, non-speculative single-request QSA prefill."""
    if main_metadata is None or index_metadata is None:
        return False
    if getattr(main_metadata, "num_actual_tokens", None) != rows:
        return False
    if getattr(main_metadata, "max_query_len", None) != rows:
        return False
    for name in ("pcp_full_graph", "qsa_idle_eager", "qsa_qli_decode"):
        if getattr(main_metadata, name, False):
            return False
    if getattr(main_metadata, "qsa_dcp_batches", None) is not None:
        return False
    if not _spec_free(index_metadata):
        return False
    if getattr(index_metadata, "num_decodes", 0) or getattr(index_metadata, "num_decode_tokens", 0):
        return False
    if getattr(index_metadata, "num_prefills", None) != 1:
        return False
    if getattr(index_metadata, "num_prefill_tokens", None) != rows:
        return False
    if getattr(index_metadata, "num_actual_tokens", None) != rows:
        return False
    if not _single_query(getattr(index_metadata, "query_start_loc", None), rows):
        return False
    if getattr(index_metadata, "max_query_len", None) != rows:
        return False
    # Ascend V2 sets max_seq_len to model capacity, not the active length.
    # Require a whole fresh prompt via seq_lens, starts and logical positions.
    capacity = getattr(index_metadata, "max_seq_len", None)
    if not isinstance(capacity, int) or capacity < rows:
        return False
    lens = _as_list(getattr(index_metadata, "seq_lens", None))
    if lens is None or len(lens) != 1 or int(lens[0]) != rows:
        return False
    positions = _as_list(getattr(index_metadata, "logical_positions", None))
    if positions is None or len(positions) != rows or [int(p) for p in positions] != list(range(rows)):
        return False
    owners = _as_list(getattr(index_metadata, "token_to_req", None))
    if owners is None or len(owners) < rows or any(int(o) != 0 for o in owners[:rows]):
        return False
    return True


def _sample(result, rows, physical_rows):
    """Freeze the live rows immediately; never compare unused padding."""
    if isinstance(result, tuple):
        if len(result) != 2 or result[1] is not None:
            raise AssertionError("Unexpected projection result: expected no bias")
        result = result[0]
    if not torch.is_tensor(result) or result.ndim != 2 or not result.shape[1]:
        raise AssertionError("Unexpected projection result shape or type")
    if result.shape[0] != physical_rows:
        raise AssertionError("Projection result has unexpected row count")
    valid = result[:rows].detach().to("cpu", copy=True)
    if not torch.isfinite(valid).all():
        raise AssertionError("Non-finite projection result")
    return valid


class _Projection:
    def __init__(self, control, kind, key, proj, metadata):
        self.control = control
        self.kind = kind
        self.key = key
        self.proj = proj
        self.metadata = metadata
        self.original = proj.forward
        self.fallbacks = 0

    def _eligible(self, x):
        if self.control.closed or not _plain_tensor(x):
            return False
        if x.ndim != 2 or not 2 <= x.shape[0] <= _MAX_ROWS or x.dtype != torch.float16:
            return False
        expected_k = getattr(self.proj, "input_size", None)
        weight = getattr(self.proj, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return False
        k = expected_k if isinstance(expected_k, int) else weight.shape[-1]
        if x.shape[1] != k or x.device != weight.device:
            return False
        ctx = _ctx()
        if ctx is None:
            return False
        mode = getattr(ctx, "cudagraph_runtime_mode", None)
        if mode is not None and getattr(mode, "name", "NONE") != "NONE":
            return False
        # The Ascend V2 runner supplies a mask even when it did not pad.
        mask = getattr(ctx, "is_padding", None)
        if mask is not None and (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.shape != (len(x),)
            or mask.detach().cpu().any()
        ):
            return False
        metadata = getattr(ctx, "attn_metadata", None)
        if not isinstance(metadata, dict):
            return False
        rows = x.shape[0]
        found = [metadata.get(key) for key in self.metadata["keys"]]
        if any(item is None for item in found):
            return False
        if self.kind.startswith("qsa"):
            return _qsa_eligible(found[0], found[1], rows)
        return _gdn_eligible(found[0], rows)

    def __call__(self, x):
        if not self._eligible(x):
            self.fallbacks += 1
            self.control.fallbacks += 1
            return self.original(x)
        rows = x.shape[0]
        # The original call runs first; its result is the only one the model sees.
        original_result = self.original(x)
        natural = [_sample(original_result, rows, rows)]
        frozen = x.detach().clone()
        natural.extend(_sample(self.original(frozen), rows, rows) for _ in range(3))
        padded_x = torch.nn.functional.pad(frozen, (0, 0, 0, _MAX_ROWS - rows))
        padded = [_sample(self.original(padded_x), rows, _MAX_ROWS) for _ in range(4)]
        self.control._record(self.key, self.kind, rows, natural, padded)
        return original_result


class _Control:
    def __init__(self, stack, runner):
        self.stack = stack
        self.sites = []
        self.projs = {}
        self.hit = set()
        self.closed = False
        self.calls = self.rows = self.padded_rows = self.fallbacks = 0
        self.shapes = {}
        self.drift = {}
        get_model = getattr(runner, "get_model", None)
        model = get_model() if callable(get_model) else None
        if model is None:
            raise ValueError("runner.get_model() did not return a model")
        core = getattr(model, "model", None)
        layers = getattr(core, "layers", None) if core is not None else None
        if layers is None or len(layers) != 40:
            raise ValueError("Expected runner.get_model().model.layers with 40 layers")
        if getattr(core, "use_hc_sequence_parallel", None) is not False:
            raise ValueError("HC sequence parallelism is not supported; expected TP AR")
        gdn = qsa = 0
        for i, layer in enumerate(layers):
            is_gdn, is_qsa = hasattr(layer, "linear_attn"), hasattr(layer, "self_attn")
            if is_gdn == is_qsa:
                raise ValueError(f"Layer {i} is not a single Qwen4 target attention layer")
            for kind, attr, name in _KINDS:
                if (kind.startswith("gdn") and not is_gdn) or (kind.startswith("qsa") and not is_qsa):
                    continue
                owner = getattr(layer, attr, None)
                proj = getattr(owner, name, None) if owner is not None else None
                if proj is None:
                    raise ValueError(f"Layer {i} {attr} lacks {name}")
                self._add(i, kind, attr, name, owner, proj)
            gdn += int(is_gdn)
            qsa += int(is_qsa)
        if (gdn, qsa) != (30, 10) or len(self.projs) != 70:
            raise ValueError("Expected both GDN and QSA: 30 linear and 10 indexed target layers")
        stack.callback(self.close)

    def _add(self, i, kind, attr, name, owner, proj):
        # Unlike GDN, Qwen4ExpQSAAttention stores layer_name, not prefix.
        prefix = getattr(owner, "prefix" if kind.startswith("gdn") else "layer_name", None)
        if not isinstance(prefix, str) or not prefix:
            raise ValueError(f"Layer {i} {attr} has no prefix")
        if kind.startswith("gdn"):
            if getattr(owner, "gqa_interleaved_layout", True):
                raise ValueError("Expected non-interleaved merged GDN projections")
            if getattr(owner, "use_packed_gdn", False):
                raise ValueError("Packed/interleaved GDN path is not supported")
            out_proj = getattr(owner, "out_proj", None)
            if getattr(out_proj, "pcp_group", None) is not None:
                raise ValueError("PCP GDN is not supported")
            keys = (prefix,)
        else:
            if getattr(owner, "fuse_indexer_projection", False):
                raise ValueError("Fused QSA projection is not supported")
            indexer = getattr(owner, "indexer", None)
            raw_prefix = getattr(getattr(indexer, "raw_key_cache", None), "prefix", None)
            if not isinstance(raw_prefix, str) or not raw_prefix:
                raise ValueError(f"{kind}:{prefix} lacks QSA metadata prefixes")
            keys = (prefix, raw_prefix)
        if getattr(proj, "tp_size", None) not in (4, 8):
            raise ValueError(f"{kind}:{prefix} is not TP4/TP8")
        weight = getattr(proj, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.float16:
            raise ValueError(f"{kind}:{prefix} has no 2D FP16 weight")
        if getattr(proj, "bias", None) is not None:
            raise ValueError(f"{kind}:{prefix} has a bias")
        if getattr(proj, "gather_output", False):
            raise ValueError(f"{kind}:{prefix} gathers outputs")
        if getattr(proj, "skip_bias_add", False):
            raise ValueError(f"{kind}:{prefix} skips bias add")
        if "forward" in vars(proj):
            raise ValueError(f"{kind}:{prefix} already has an instance forward")
        key = f"{kind}:{prefix}"
        site = _Projection(self, kind, key, proj, {"keys": keys})
        self.projs[key] = site
        self.sites.append(key)
        _override(self.stack, proj, "forward", site)

    def _record(self, key, kind, rows, natural, padded):
        ref = natural[0]
        if any(t.dtype != ref.dtype or t.shape != ref.shape for t in (*natural, *padded)):
            raise AssertionError("Projection result shape or dtype changed")
        natural_equal = all(torch.equal(t, ref) for t in natural[1:])
        padded_equal = all(torch.equal(t, padded[0]) for t in padded[1:])
        cross_equal = torch.equal(ref, padded[0])
        max_abs = (ref.float() - padded[0].float()).abs().max().item()
        entry = self.drift.setdefault(kind, {"samples": 0, "original": 0, "padded": 0, "cross": 0, "max_abs": 0.0})
        entry["samples"] += 1
        entry["original"] += int(not natural_equal)
        entry["padded"] += int(not padded_equal)
        entry["cross"] += int(not cross_equal)
        entry["max_abs"] = max(entry["max_abs"], max_abs)
        self.hit.add(key)
        self.calls += 1
        self.rows += rows
        self.padded_rows += _MAX_ROWS
        self.shapes[rows] = self.shapes.get(rows, 0) + 1

    def stats(self):
        kinds = {}
        for kind in self.drift:
            kinds[kind] = sum(1 for key in self.hit if key.startswith(kind + ":"))
        return {
            "calls": self.calls,
            "verify_calls": self.calls,
            "sites": len(self.hit),
            "registered": len(self.sites),
            "kinds": kinds,
            "rows": self.rows,
            "padded_rows": self.padded_rows,
            "fallbacks": self.fallbacks,
            "max_rows": _MAX_ROWS,
            "shapes": {str(rows): count for rows, count in sorted(self.shapes.items())},
            "drift": {kind: dict(entry) for kind, entry in sorted(self.drift.items())},
        }

    def close(self):
        self.closed = True


def attach(stack, runner):
    """Install read-only shape drift observation on the runner's instantiated projections."""
    return _Control(stack, runner)
