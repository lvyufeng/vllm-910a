# SPDX-License-Identifier: Apache-2.0
"""Lossless host-page transfer of registered hybrid KV cache components."""

# ruff: noqa: TRY004 - validation uses one ValueError contract for all bad inputs.

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be an integer, got a bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{what} must be an integer, got {type(value).__name__}") from exc


@dataclass(frozen=True)
class _LayerPlan:
    name: str
    group_index: int
    components: tuple[torch.Tensor, ...]
    scales: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[torch.dtype, ...]

    def key(self, component_index: int, logical_index: int) -> str:
        return f"g{self.group_index}.{self.name}.c{component_index}.i{logical_index}"


class HybridPages:
    """Pack and restore manager-owned pages from live cache component views.

    ``block_ids`` contains one block-id list per entry in
    ``kv_cache_config.kv_cache_groups``.  A block id addresses the rows
    ``[id * scale, (id + 1) * scale)`` of each component, where
    ``scale = component.shape[0] // kv_cache_config.num_blocks``.  Keys use
    the logical position in the input list, so producer and consumer may use
    different physical block ids.  Null ids are rejected and ids are global
    across groups and may not repeat.
    """

    def __init__(self, kv_cache_config: Any, kv_caches: Mapping[str, Any]) -> None:
        try:
            num_blocks = _as_int(kv_cache_config.num_blocks, "num_blocks")
        except AttributeError as exc:
            raise ValueError("kv_cache_config must expose num_blocks") from exc
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if not isinstance(kv_caches, Mapping):
            raise ValueError("kv_caches must be a mapping of layer name to component tensors")

        groups = getattr(kv_cache_config, "kv_cache_groups", None)
        if not isinstance(groups, (tuple, list)) or not groups:
            raise ValueError("kv_cache_config.kv_cache_groups must be a non-empty sequence")

        self._num_blocks = num_blocks
        self._groups: list[tuple[_LayerPlan, ...]] = []
        seen_layers: set[str] = set()
        for group_index, group in enumerate(groups):
            layer_names = getattr(group, "layer_names", None)
            if not isinstance(layer_names, (tuple, list)) or not layer_names:
                raise ValueError(f"group {group_index} must expose a non-empty layer_names sequence")
            layers: list[_LayerPlan] = []
            for layer_index, layer_name in enumerate(layer_names):
                if not isinstance(layer_name, str) or not layer_name:
                    raise ValueError(f"group {group_index} layer {layer_index} has an invalid name")
                if layer_name in seen_layers:
                    raise ValueError(f"layer {layer_name!r} is listed in more than one group")
                seen_layers.add(layer_name)
                if layer_name not in kv_caches:
                    raise ValueError(f"kv_caches is missing layer {layer_name!r}")
                components = self._components(kv_caches[layer_name], layer_name)
                scales: list[int] = []
                shapes: list[tuple[int, ...]] = []
                dtypes: list[torch.dtype] = []
                for component_index, tensor in enumerate(components):
                    if tensor.ndim < 1 or tensor.shape[0] <= 0:
                        raise ValueError(
                            f"layer {layer_name!r} component {component_index} must have a positive first axis"
                        )
                    if tensor.shape[0] % num_blocks:
                        raise ValueError(
                            f"layer {layer_name!r} component {component_index} first axis "
                            f"{tensor.shape[0]} is not divisible by num_blocks {num_blocks}"
                        )
                    scale = tensor.shape[0] // num_blocks
                    scales.append(scale)
                    shapes.append((scale, *tensor.shape[1:]))
                    dtypes.append(tensor.dtype)
                layers.append(
                    _LayerPlan(
                        name=layer_name,
                        group_index=group_index,
                        components=components,
                        scales=tuple(scales),
                        shapes=tuple(shapes),
                        dtypes=tuple(dtypes),
                    )
                )
            self._groups.append(tuple(layers))

    @staticmethod
    def _components(value: Any, layer_name: str) -> tuple[torch.Tensor, ...]:
        if isinstance(value, torch.Tensor):
            components = (value,)
        elif isinstance(value, (tuple, list)) and value:
            components = tuple(value)
        else:
            raise ValueError(f"layer {layer_name!r} must map to a tensor or a non-empty tuple/list of tensors")
        for component_index, tensor in enumerate(components):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"layer {layer_name!r} component {component_index} is not a tensor: {type(tensor).__name__}"
                )
            if tensor.layout != torch.strided:
                raise ValueError(f"layer {layer_name!r} component {component_index} must use strided layout")
        return components

    def _checked_block_ids(self, block_ids: Any) -> tuple[tuple[int, ...], ...]:
        if not isinstance(block_ids, (tuple, list)):
            raise ValueError("block_ids must be a tuple/list with one entry per kv cache group")
        if len(block_ids) != len(self._groups):
            raise ValueError(f"block_ids has {len(block_ids)} groups, expected {len(self._groups)}")
        checked: list[tuple[int, ...]] = []
        seen: set[int] = set()
        for group_index, raw_ids in enumerate(block_ids):
            if not isinstance(raw_ids, (list, tuple)):
                raise ValueError(f"group {group_index} block_ids must be a list/tuple")
            ids: list[int] = []
            for raw_id in raw_ids:
                block_id = _as_int(raw_id, f"group {group_index} block id")
                if block_id < 0 or block_id >= self._num_blocks:
                    raise ValueError(f"group {group_index} block id {block_id} is outside [0, {self._num_blocks})")
                if block_id == 0:
                    raise ValueError(f"group {group_index} contains null block id 0")
                if block_id in seen:
                    raise ValueError(f"block id {block_id} appears more than once across groups")
                seen.add(block_id)
                ids.append(block_id)
            if not ids:
                raise ValueError(f"group {group_index} must contain at least one block id")
            checked.append(tuple(ids))
        return tuple(checked)

    def _expected(self, block_ids: tuple[tuple[int, ...], ...]) -> dict[str, tuple[_LayerPlan, int, int]]:
        expected: dict[str, tuple[_LayerPlan, int, int]] = {}
        for group_index, layers in enumerate(self._groups):
            for layer in layers:
                for component_index in range(len(layer.components)):
                    for logical_index, block_id in enumerate(block_ids[group_index]):
                        expected[layer.key(component_index, logical_index)] = (
                            layer,
                            component_index,
                            block_id,
                        )
        return expected

    def pack(self, block_ids: tuple[list[int], ...]) -> dict[str, torch.Tensor]:
        """Return independent contiguous CPU tensors for the requested pages."""
        checked = self._checked_block_ids(block_ids)
        packed: dict[str, torch.Tensor] = {}
        for group_index, layers in enumerate(self._groups):
            for layer in layers:
                for component_index, (tensor, scale) in enumerate(zip(layer.components, layer.scales, strict=True)):
                    for logical_index, block_id in enumerate(checked[group_index]):
                        start = block_id * scale
                        page = tensor[start : start + scale]
                        packed[layer.key(component_index, logical_index)] = (
                            page.detach().to(device="cpu", copy=True).contiguous()
                        )
        return packed

    def restore(self, block_ids: tuple[list[int], ...], tensors: Mapping[str, torch.Tensor]) -> None:
        """Validate the complete payload, then write every requested page."""
        checked = self._checked_block_ids(block_ids)
        if not isinstance(tensors, Mapping):
            raise ValueError("tensors must be a mapping produced by pack()")
        if any(not isinstance(key, str) for key in tensors):
            raise ValueError("tensors keys must be strings produced by pack()")
        expected = self._expected(checked)
        actual_keys = set(tensors.keys())
        expected_keys = set(expected)
        missing = expected_keys - actual_keys
        extra = actual_keys - expected_keys
        if missing or extra:
            raise ValueError(
                f"tensor keys do not match block_ids: missing={sorted(missing)}, extra={sorted(extra)}"
            )

        for key, (layer, component_index, _block_id) in expected.items():
            source = tensors[key]
            if not isinstance(source, torch.Tensor):
                raise ValueError(f"payload {key!r} is not a tensor: {type(source).__name__}")
            if source.device.type != "cpu" or source.layout != torch.strided or not source.is_contiguous():
                raise ValueError(f"payload {key!r} must be a contiguous CPU tensor")
            expected_dtype = layer.dtypes[component_index]
            if source.dtype != expected_dtype:
                raise ValueError(f"payload {key!r} has dtype {source.dtype}, expected {expected_dtype}")
            expected_shape = layer.shapes[component_index]
            if tuple(source.shape) != expected_shape:
                raise ValueError(f"payload {key!r} has shape {tuple(source.shape)}, expected {expected_shape}")

        for key, (layer, component_index, block_id) in expected.items():
            scale = layer.scales[component_index]
            start = block_id * scale
            layer.components[component_index][start : start + scale].copy_(tensors[key])


__all__ = ["HybridPages"]
