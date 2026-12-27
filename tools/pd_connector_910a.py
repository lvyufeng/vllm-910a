# SPDX-License-Identifier: Apache-2.0
"""Diagnostic single-request PD handoff connector for 910A (vLLM 0.35).

Prefill (producer) saves the KV pages of its first request in ``wait_for_save``
at the end of the prefill forward; decode (consumer) restores them
synchronously in ``start_load_kv`` before the forward.  The transport is a
private directory of per-TP-rank self-describing safetensors files published
with an atomic no-clobber hardlink.  A hit requires every rank file to exist,
to agree with the other ranks, and to match the consumer's kv-cache config and
the request's exact token prefix.  One handoff per producer engine instance.

``kv_transfer_config`` (build it with :func:`make_kv_transfer_config`)::

    P: {"kv_connector": "PdHandoffConnector910A", "kv_connector_module_path":
        "pd_connector_910a", "kv_role": "kv_producer",
        "kv_connector_extra_config": {"state_dir": "/abs/fresh/private/dir"}}
    D: the same with "kv_role": "kv_consumer" and the same ``state_dir``.

Both roles require ``max_num_seqs=1``, no speculative decoding and no prefix
caching; TP only (PP=DP=DCP=1, world_size=TP).  The producer runs one
unchunked trusted text prompt with ``max_tokens=1`` and length L where L+1
fits ``max_num_batched_tokens`` and ``max_model_len``; the consumer runs the
same prefix plus one token and loads the first L tokens from the handoff.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger

# This is an external module: use the engine's configured log handler.
logger = init_logger("vllm.pd_connector_910a")

_CONNECTOR_NAME = "PdHandoffConnector910A"
_CONNECTOR_MODULE = "pd_connector_910a"
_FORMAT = "qwen4-pd-910a-v1"
_METADATA_KEY = "qwen4_pd_handoff"
_STATE_MANAGERS = frozenset({"MambaManager", "CircularBufferManager", "CrossAttentionManager"})


def _cdiv(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _sha256_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _request_prompt_tokens(request: Any) -> list[int] | None:
    if getattr(request, "prompt_embeds", None) is not None or getattr(request, "mm_features", None):
        return None
    if getattr(request, "lora_request", None) is not None:
        return None
    value = getattr(request, "prompt_token_ids", None)
    if value is None:
        return None
    try:
        tokens = [int(token) for token in (value.tolist() if hasattr(value, "tolist") else value)]
    except (TypeError, ValueError):
        return None
    if int(getattr(request, "num_prompt_tokens", len(tokens))) != len(tokens):
        return None
    return tokens


def _group_info(group: Any) -> tuple[dict[str, Any], str, int, bool]:
    """Return (layer specs, manager name, block size, token-indexed blocks).

    Mirrors KVCacheManager.get_block_ids_for_computed_tokens: attention groups
    hold cdiv(tokens, block_size) blocks; state groups (mamba, circular buffer,
    cross-attention) hold one.
    """
    specs = getattr(group, "kv_cache_specs", None)
    if not isinstance(specs, Mapping):
        specs = {name: getattr(group, "kv_cache_spec", None) for name in group.layer_names}
    manager_cls = getattr(group, "manager_cls", None) or getattr(getattr(group, "manager_config", None), "manager_cls", None)
    manager = str(getattr(manager_cls, "__name__", manager_cls))
    block_size = getattr(group, "block_size", None) or getattr(getattr(group, "kv_cache_spec", None), "block_size", None)
    if block_size is None:
        raise ValueError("kv cache group does not expose block_size")
    return {str(name): specs.get(name) for name in group.layer_names}, manager, int(block_size), manager not in _STATE_MANAGERS

def _config_sig(vllm_config: Any, kv_cache_config: Any, tp_size: int) -> str:
    model = str(getattr(vllm_config.model_config, "model", "") or "")
    model = os.path.realpath(model) if model and os.path.exists(model) else model
    groups = []
    for group in kv_cache_config.kv_cache_groups:
        specs, manager, block_size, token_blocks = _group_info(group)
        layers = [[name, repr(specs[name])] for name in specs]
        groups.append([manager, block_size, token_blocks, layers])
    value = [model, str(getattr(vllm_config.model_config, "dtype", "")), tp_size, int(kv_cache_config.num_blocks), groups]
    return _sha256_json(value)


def _prepare_state_dir(state_dir: Any, *, require_empty: bool) -> str:
    if not isinstance(state_dir, str) or not state_dir or not os.path.isabs(state_dir):
        raise ValueError(f"state_dir must be a non-empty absolute path, got {state_dir!r}")
    path = Path(state_dir)
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"cannot create state_dir {path}: {exc}") from exc
    info = os.lstat(path)
    if (
        stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077
        or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
    ):
        raise ValueError(f"state_dir {path} must be an owner-only 0700 real directory owned by the current user")
    entries = sorted(os.listdir(path))
    if require_empty and entries:
        raise ValueError(f"state_dir {path} must be empty for a fresh producer handoff; found {entries[:5]}")
    return str(path)

def _rank_path(state_dir: str, rank: int) -> Path:
    return Path(state_dir) / f"handoff.r{int(rank)}.safetensors"


def _normalize_base(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or raw.get("format") != _FORMAT:
        raise ValueError(f"unexpected handoff descriptor: {raw!r}"[:200])
    prefix_tokens = [int(token) for token in raw["prefix_tokens"]]
    counts = [int(count) for count in raw["group_block_counts"]]
    if int(raw["prefix_len"]) != len(prefix_tokens) or not prefix_tokens or not counts or min(counts) < 1:
        raise ValueError("malformed handoff descriptor lengths")
    return {
        "format": _FORMAT, "prefix_len": len(prefix_tokens), "prefix_tokens": prefix_tokens,
        "config_sig": str(raw["config_sig"]), "tp_size": int(raw["tp_size"]),
        "num_blocks": int(raw["num_blocks"]), "group_block_counts": counts,
        "request_id": str(raw.get("request_id", "")),
    }

def _read_descriptor(path: Path) -> dict[str, Any] | None:
    from safetensors import safe_open

    if os.path.islink(path) or not path.is_file():
        return None
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        raw = (handle.metadata() or {}).get(_METADATA_KEY)
    parsed = json.loads(raw) if raw is not None else None
    return parsed if isinstance(parsed, dict) else None


def _load_payload(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    from safetensors import safe_open

    if os.path.islink(path) or not path.is_file():
        raise FileNotFoundError(f"handoff rank file is missing: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        raw = (handle.metadata() or {}).get(_METADATA_KEY)
        if raw is None:
            raise ValueError(f"{path} has no {_METADATA_KEY!r} metadata")
        descriptor = json.loads(raw)
        tensors = {key: handle.get_tensor(key).detach().cpu().contiguous() for key in handle.keys()}
    return descriptor, tensors


def _write_rank_file(path: Path, tensors: Mapping[str, torch.Tensor], descriptor: Mapping[str, Any]) -> None:
    """Publish one rank file: temp file + fsync + atomic no-clobber hardlink."""
    from safetensors.torch import save_file

    payload = {str(key): tensor.detach().cpu().contiguous() for key, tensor in tensors.items()}
    if not payload:
        raise ValueError("refusing to write an empty handoff payload")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        save_file(payload, str(temp_path), metadata={_METADATA_KEY: json.dumps(dict(descriptor), sort_keys=True)})
        with open(temp_path, "rb") as handle:
            os.fsync(handle.fileno())
        try:
            os.link(temp_path, path)
        except FileExistsError as exc:
            raise FileExistsError(f"refusing to overwrite {path}; use a fresh state_dir per handoff") from exc
    finally:
        temp_path.unlink(missing_ok=True)

def handoff_paths(state_dir: str, tp_size: int) -> list[str]:
    if not state_dir or int(tp_size) < 1:
        raise ValueError("state_dir must be set and tp_size must be >= 1")
    return [str(_rank_path(state_dir, rank)) for rank in range(int(tp_size))]


def read_descriptor(state_dir: str, tp_size: int) -> dict[str, Any] | None:
    """Return the common descriptor once all TP rank files exist and agree."""
    if not state_dir or not os.path.isdir(state_dir) or int(tp_size) < 1:
        return None
    common: dict[str, Any] | None = None
    for rank in range(int(tp_size)):
        try:
            raw = _read_descriptor(_rank_path(state_dir, rank))
            if raw is None or int(raw["tp_rank"]) != rank:
                return None
            base = _normalize_base(raw)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None
        if base["tp_size"] != int(tp_size) or (common is not None and base != common):
            return None
        common = base
    return common


def wait_for_handoff(state_dir: str, prefix_tokens: Sequence[int], tp_size: int, timeout_s: float = 30.0) -> dict[str, Any]:
    """Block until all TP rank files for ``prefix_tokens`` are ready."""
    expected = [int(token) for token in prefix_tokens]
    if not expected:
        raise ValueError("prefix_tokens must not be empty")
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        common = read_descriptor(state_dir, tp_size)
        if common is not None:
            if common["prefix_tokens"] != expected:
                raise ValueError(f"handoff in {state_dir} is for a different prefix (len={common['prefix_len']})")
            return common
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {tp_size} handoff rank file(s) in {state_dir}")
        time.sleep(0.01)


def make_kv_transfer_config(
    state_dir: str, *, producer: bool, module_path: str = _CONNECTOR_MODULE, connector: str = _CONNECTOR_NAME
) -> dict[str, Any]:
    if not isinstance(state_dir, str) or not os.path.isabs(state_dir):
        raise ValueError(f"state_dir must be an absolute path, got {state_dir!r}")
    return {
        "kv_connector": connector,
        "kv_connector_module_path": module_path,
        "kv_role": "kv_producer" if producer else "kv_consumer",
        "kv_connector_extra_config": {"state_dir": state_dir},
    }


@dataclass(frozen=True)
class TransferSpec:
    req_id: str
    block_ids: tuple[tuple[int, ...], ...]
    descriptor: dict[str, Any]


@dataclass(frozen=True)
class PdHandoffMetadata(KVConnectorMetadata):
    saves: tuple[TransferSpec, ...] = ()
    loads: tuple[TransferSpec, ...] = ()


def _import_hybrid_pages():
    from vllm_ascend.distributed.kv_transfer.pages_910a import HybridPages

    return HybridPages


class PdHandoffConnector910A(KVConnectorBase_V1, SupportsHMA):
    """Synchronous single-request diagnostic PD handoff (P producer / D consumer)."""

    def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        if role not in (KVConnectorRole.SCHEDULER, KVConnectorRole.WORKER):
            raise ValueError(f"unsupported connector role {role!r}")
        self._is_scheduler = role == KVConnectorRole.SCHEDULER
        parallel = vllm_config.parallel_config
        scheduler, cache = vllm_config.scheduler_config, vllm_config.cache_config
        tp_size = int(parallel.tensor_parallel_size)
        groups = getattr(kv_cache_config, "kv_cache_groups", None)
        if (
            tp_size < 1
            or int(getattr(parallel, "pipeline_parallel_size", 1)) != 1
            or int(getattr(parallel, "data_parallel_size", 1)) != 1
            or int(getattr(parallel, "decode_context_parallel_size", 1)) != 1
            or int(getattr(parallel, "world_size", tp_size)) != tp_size
        ):
            raise ValueError("PdHandoffConnector910A supports TP only (PP=DP=DCP=1, world_size=TP)")
        # AttentionSpec.dcp_sharded describes the layout when DCP is used;
        # even a single DCP rank has this flag. The degree is checked above.
        if any(not getattr(group, "enable_kv_transfer", True) for group in groups or ()):
            raise ValueError("PdHandoffConnector910A requires every kv cache group to be transferable")
        if int(scheduler.max_num_seqs) != 1 or bool(cache.enable_prefix_caching):
            raise ValueError("PdHandoffConnector910A requires max_num_seqs=1 and enable_prefix_caching=False")
        if getattr(vllm_config, "speculative_config", None) is not None:
            raise ValueError("PdHandoffConnector910A requires speculative decoding disabled")
        if not groups or int(kv_cache_config.num_blocks) <= 0:
            raise ValueError("PdHandoffConnector910A requires a non-empty hybrid kv-cache layout")
        extra = dict(getattr(self._kv_transfer_config, "kv_connector_extra_config", None) or {})
        if set(extra) - {"state_dir"}:
            raise ValueError(f"unsupported kv_connector_extra_config keys: {sorted(set(extra) - {'state_dir'})}")
        kv_role = getattr(self._kv_transfer_config, "kv_role", None)
        if kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError(f"kv_role must be 'kv_producer' or 'kv_consumer', got {kv_role!r}")
        self._is_producer = kv_role == "kv_producer"
        self._state_dir = _prepare_state_dir(extra.get("state_dir"), require_empty=self._is_scheduler and self._is_producer)
        self._tp_size, self._num_blocks = tp_size, int(kv_cache_config.num_blocks)
        self._max_bt = int(getattr(scheduler, "max_num_batched_tokens", 0) or 0)
        self._max_model_len = int(getattr(vllm_config.model_config, "max_model_len", 0) or 0)
        self._groups = [_group_info(group)[2:] for group in groups]  # (block_size, token_blocks)
        self._config_sig = _config_sig(vllm_config, kv_cache_config, tp_size)
        self._pending_loads: dict[str, TransferSpec] = {}
        self._producer_used, self._wait_logged, self._tp_rank, self._pages = False, set(), None, None

    def _expected_counts(self, prefix_len: int) -> list[int]:
        return [_cdiv(prefix_len, block_size) if token_blocks else 1 for block_size, token_blocks in self._groups]

    def _rank(self) -> int:
        if self._tp_rank is None:
            try:
                from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

                self._tp_rank = int(get_tensor_model_parallel_rank())
            except Exception:
                self._tp_rank = int(self._vllm_config.parallel_config.rank)
            if not 0 <= self._tp_rank < self._tp_size:
                raise RuntimeError(f"invalid worker rank {self._tp_rank} for tp_size={self._tp_size}")
        return self._tp_rank

    # ---- scheduler side -------------------------------------------------
    def _scan_handoff(self, prefix: list[int], prefix_len: int) -> tuple[str, dict[str, Any] | None, str]:
        parsed: dict[int, dict[str, Any]] = {}
        missing: list[int] = []
        for rank in range(self._tp_size):
            path = _rank_path(self._state_dir, rank)
            if not os.path.lexists(path):
                missing.append(rank)
                continue
            try:
                raw = _read_descriptor(path)
                if raw is None:
                    return "miss", None, f"rank {rank} {path.name} has no handoff metadata"
                base, tp_rank = _normalize_base(raw), int(raw["tp_rank"])
            except Exception as exc:
                return "miss", None, f"rank {rank} {path.name} is unreadable: {exc}"
            if tp_rank != rank:
                return "miss", None, f"rank {rank} file declares tp_rank={tp_rank}"
            if base["prefix_len"] != prefix_len or base["prefix_tokens"] != prefix:
                return "miss", None, f"prefix mismatch on rank {rank} (file len={base['prefix_len']})"
            expected = (self._tp_size, self._config_sig, self._num_blocks)
            if (base["tp_size"], base["config_sig"], base["num_blocks"]) != expected:
                return "miss", None, f"handoff config on rank {rank} does not match this engine"
            parsed[rank] = base
        if not parsed:
            return "miss", None, ""
        common = next(iter(parsed.values()))
        if any(base != common for base in parsed.values()):
            return "miss", None, "rank descriptors disagree"
        if common["group_block_counts"] != self._expected_counts(prefix_len):
            return "miss", None, f"block counts {common['group_block_counts']} do not match this layout"
        if missing:
            return "wait", None, f"ranks still pending: {missing}"
        return "hit", common, ""

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int):
        if not self._is_scheduler or self._is_producer or int(num_computed_tokens) != 0:
            return 0, False
        req_id = str(getattr(request, "request_id", ""))
        prompt = _request_prompt_tokens(request)
        if prompt is None:
            return 0, False
        n = len(prompt)
        if n < 2 or (self._max_bt and n > self._max_bt) or (self._max_model_len and n > self._max_model_len):
            logger.warning("PdHandoffConnector910A: no handoff for %s: prompt length %d is outside the limits", req_id, n)
            return 0, False
        status, _descriptor, reason = self._scan_handoff(prompt[:-1], n - 1)
        if status == "hit":
            logger.info("PdHandoffConnector910A: prefix hit req=%s prefix_len=%d tp_size=%d", req_id, n - 1, self._tp_size)
            return n - 1, False
        if status == "wait":
            if req_id not in self._wait_logged:
                self._wait_logged.add(req_id)
                logger.warning("PdHandoffConnector910A: no handoff yet for %s (%s); waiting for all ranks", req_id, reason)
            return None, False
        if reason:
            logger.warning("PdHandoffConnector910A: no handoff for %s: %s", req_id, reason)
        return 0, False

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        if self._is_producer or int(num_external_tokens) <= 0:
            return
        prompt = _request_prompt_tokens(request)
        if prompt is None or int(num_external_tokens) != len(prompt) - 1:
            raise RuntimeError("consumer external token count does not match a trusted prompt")
        req_id, prefix_len = str(request.request_id), len(prompt) - 1
        status, descriptor, reason = self._scan_handoff(prompt[:-1], prefix_len)
        if status != "hit" or descriptor is None:
            raise RuntimeError(f"handoff unavailable after reporting a hit: {status} {reason}")
        expected = self._expected_counts(prefix_len)
        ids_by_group = [[int(block_id) for block_id in group] for group in blocks.get_block_ids()]
        if descriptor["group_block_counts"] != expected or len(ids_by_group) != len(expected):
            raise RuntimeError(f"handoff block counts {descriptor['group_block_counts']} do not match {expected}")
        selected = []
        for group, count in zip(ids_by_group, expected, strict=True):
            if len(group) < count:
                raise RuntimeError(f"allocated {len(group)} blocks but the handoff needs {count}")
            selected.append(tuple(group[:count]))
        self._pending_loads[req_id] = TransferSpec(req_id, tuple(selected), descriptor)

    def _plan_producer_save(self, scheduler_output: Any) -> TransferSpec | None:
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []
        if not new_reqs:
            return None
        self._producer_used = True
        req, req_id = new_reqs[0], str(new_reqs[0].req_id)
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        params = getattr(req, "sampling_params", None)
        prompt = _request_prompt_tokens(req) or []
        piti = getattr(req, "prompt_is_token_ids", None)
        block_ids = tuple(tuple(int(b) for b in group) for group in getattr(req, "block_ids", ()))
        n, total = len(prompt), int(getattr(scheduler_output, "total_num_scheduled_tokens", -1))
        expected = self._expected_counts(n)
        bad = (
            len(new_reqs) != 1 or list(scheduled) != [req_id],
            not prompt or (piti is not None and not all(piti)),
            params is None or getattr(params, "max_tokens", None) != 1,
            int(getattr(req, "num_computed_tokens", -1)) != 0,
            scheduled != {req_id: n} or total != n,
            bool(getattr(scheduler_output, "scheduled_spec_decode_tokens", None)),
            (self._max_bt and n + 1 > self._max_bt) or (self._max_model_len and n + 1 > self._max_model_len),
            len(block_ids) != len(expected) or [len(g) for g in block_ids] != expected,
        )
        reasons = (
            "exactly one request per prefill step is supported",
            "only trusted text token prompts are supported",
            "the producer request must use max_tokens=1",
            "the producer request must start from a fresh prefill",
            "the producer prefill must be unchunked and cover the whole prompt",
            "speculative tokens are not supported",
            "prompt length + 1 exceeds max_num_batched_tokens or max_model_len",
            f"allocated block counts {[len(g) for g in block_ids]} do not match expected {expected}",
        )
        reason = next((text for flag, text in zip(bad, reasons) if flag), "")
        if reason:
            logger.error("PdHandoffConnector910A: producer request %s not handed off: %s", req_id, reason)
            return None
        descriptor = {
            "format": _FORMAT, "prefix_len": n, "prefix_tokens": prompt, "config_sig": self._config_sig,
            "tp_size": self._tp_size, "num_blocks": self._num_blocks,
            "group_block_counts": expected, "request_id": req_id,
        }
        logger.info("PdHandoffConnector910A: planned handoff request=%s prefix_len=%d", req_id, n)
        return TransferSpec(req_id, block_ids, descriptor)

    def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
        if not self._is_scheduler:
            return PdHandoffMetadata()
        if self._is_producer:
            save = None if self._producer_used else self._plan_producer_save(scheduler_output)
            return PdHandoffMetadata(saves=(save,)) if save is not None else PdHandoffMetadata()
        loads = tuple(self._pending_loads.values())
        self._pending_loads.clear()
        return PdHandoffMetadata(loads=loads)

    def request_finished_all_groups(self, request: Any, block_ids: tuple[list[int], ...]):
        return False, None

    def may_load_async(self, request: Any) -> bool:
        return False

    # ---- worker side ----------------------------------------------------
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._is_scheduler or not kv_caches:
            return
        self._pages = _import_hybrid_pages()(self._kv_cache_config, kv_caches)
        logger.info("PdHandoffConnector910A: registered live views rank=%d/%d", self._rank(), self._tp_size)

    def _restore_one(self, spec: TransferSpec) -> None:
        if self._pages is None:
            raise RuntimeError("PdHandoffConnector910A: register_kv_caches was not called on this worker")
        rank = self._rank()
        raw, tensors = _load_payload(_rank_path(self._state_dir, rank))
        if _normalize_base(raw) != spec.descriptor or int(raw["tp_rank"]) != rank:
            raise RuntimeError(f"rank {rank} handoff descriptor does not match the scheduled load {spec.req_id!r}")
        self._pages.restore(spec.block_ids, tensors)
        # This diagnostic intentionally synchronizes before the first forward.
        # Compare bytes, including NaN payloads and signed zeros in unused slots.
        restored = self._pages.pack(spec.block_ids)
        for key, source in tensors.items():
            if not torch.equal(restored[key].view(torch.uint8), source.view(torch.uint8)):
                raise RuntimeError(f"rank {rank} handoff readback mismatch: {key}")
        logger.info(
            "PdHandoffConnector910A: verified restore request=%s rank=%d prefix_len=%d components=%d bytes=%d",
            spec.req_id, rank, spec.descriptor["prefix_len"], len(tensors), sum(t.nbytes for t in tensors.values()),
        )

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        meta = self._connector_metadata
        if not isinstance(meta, PdHandoffMetadata) or not meta.loads:
            return
        if self._is_producer:
            raise RuntimeError("PdHandoffConnector910A: producer received load metadata")
        for load in meta.loads:
            self._restore_one(load)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any) -> None:
        return

    def _save_one(self, spec: TransferSpec) -> None:
        if self._pages is None:
            raise RuntimeError("PdHandoffConnector910A: register_kv_caches was not called on this worker")
        base, rank = spec.descriptor, self._rank()
        if (
            base["config_sig"] != self._config_sig
            or base["tp_size"] != self._tp_size
            or base["num_blocks"] != self._num_blocks
            or base["group_block_counts"] != self._expected_counts(base["prefix_len"])
        ):
            raise RuntimeError("producer handoff descriptor does not match this worker's config")
        tensors = self._pages.pack(spec.block_ids)
        _write_rank_file(_rank_path(self._state_dir, rank), tensors, {**base, "tp_rank": rank})
        logger.info("PdHandoffConnector910A: published handoff request=%s rank=%d prefix_len=%d", spec.req_id, rank, base["prefix_len"])

    def wait_for_save(self) -> None:
        meta = self._connector_metadata
        if not isinstance(meta, PdHandoffMetadata) or not meta.saves:
            return
        if not self._is_producer:
            raise RuntimeError("PdHandoffConnector910A: consumer received save metadata")
        for save in meta.saves:
            self._save_one(save)


__all__ = [
    "PdHandoffConnector910A",
    "PdHandoffMetadata",
    "TransferSpec",
    "handoff_paths",
    "make_kv_transfer_config",
    "read_descriptor",
    "wait_for_handoff",
]
