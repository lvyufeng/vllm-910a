# SPDX-License-Identifier: Apache-2.0
"""Record the local attention output projection and its TP sum on one ACL stream.

Only the bias-free Qwen4 output sites are eligible. vLLM's regular HCCL
process group and all other collectives stay untouched. The extra communicator
is bootstrapped over the existing TP CPU group; it outlives every RI recording.
"""

from contextlib import ExitStack
from functools import partial

import torch

if __package__:
    from .ri_decode_910a import _record, _StreamBound
else:
    from ri_decode_910a import _record, _StreamBound


class _Projection(_StreamBound):
    def __init__(self, comm, layer, x):
        self.device = x.device
        self.comm = comm
        self.layer = layer
        self.weight = layer.weight
        self.ptr = self.weight.data_ptr()
        self.x = x.new_empty(x.shape)
        self.out = x.new_empty((len(x), self.weight.shape[0]))

    def stage(self, x):
        self.bind_stream()
        if self.layer.weight is not self.weight or self.weight.data_ptr() != self.ptr:
            raise RuntimeError("Attention projection weight changed after recording")
        if x.device != self.device or x.dtype != self.x.dtype or x.shape != self.x.shape:
            raise RuntimeError("Attention projection input changed layout")
        self.x.copy_(x)

    def compute(self):
        # AscendUnquantizedLinearMethod.apply delegates to F.linear. Do not
        # call layer.forward recursively or capture the default TP group.
        local = torch.nn.functional.linear(self.x, self.weight)
        stream = torch.npu.current_stream(self.device)
        reduced = self.comm.all_reduce(local, stream=stream)
        if reduced is None:
            raise RuntimeError("Private TP communicator disabled during capture")
        self.out.copy_(reduced)


class ProjectionReplay:
    """One graph per live weight and row count. Inputs may change every step."""

    def __init__(self, comm, verify, *, record=_record):
        self.comm = comm
        self.verify = verify
        self.record = record
        self.stack = ExitStack()
        self.graphs = {}
        self.sites = set()
        self.calls = self.checked = self.fallbacks = self.draft_calls = 0
        self.closed = False

    def __call__(self, layer, original, draft, input_, **kwargs):
        if self.closed:
            raise RuntimeError("Closed attention projection graph")
        x = input_
        if kwargs or not isinstance(x, torch.Tensor) or x.ndim != 2 or len(x) not in (1, 2):
            self.fallbacks += 1
            return original(x, **kwargs)
        if x.dtype != torch.float16 or x.device != self.comm.device or x.shape[1] != layer.weight.shape[1]:
            raise ValueError("Unsupported input for TP projection replay")
        key = (id(layer), len(x))
        first = key not in self.graphs
        try:
            if first:
                region = _Projection(self.comm, layer, x)
                region.stage(x)
                replay = self.stack.enter_context(self.record(region))
            else:
                region, replay = self.graphs[key]
                region.stage(x)
            if first or self.verify:
                region.out.fill_(float("nan"))
            replay()
            if first or self.verify:
                # Calling the saved forward uses the ordinary vLLM collective.
                # All ranks compare the same complete reduced output.
                expected, bias = original(x)
                actual, ref = region.out.cpu(), expected.cpu()
                if bias is not None or not torch.isfinite(ref).all() or not torch.equal(actual, ref):
                    delta = (actual.float() - ref.float()).abs().max().item()
                    raise RuntimeError(f"TP projection replay differs from vLLM: max_abs={delta}")
                self.checked += 1
            if first:
                self.graphs[key] = region, replay
            self.calls += 1
            self.draft_calls += int(draft)
            self.sites.add(id(layer))
            return region.out.clone(), None
        except BaseException:
            self.close()
            raise

    def stats(self):
        return dict(
            calls=self.calls,
            verify_calls=self.checked,
            draft_calls=self.draft_calls,
            sites=len(self.sites),
            graphs=len(self.graphs),
            fallbacks=self.fallbacks,
        )

    def close(self):
        if not self.closed:
            self.closed = True
            self.stack.close()
            self.graphs.clear()


def _sites(runner, tp):
    target = runner.get_model().model.layers
    draft = runner.speculator.model.model.layers if runner.speculator is not None else ()
    if len(target) != 40 or len(draft) != int(runner.speculator is not None):
        raise ValueError("Expected 40 Qwen4 blocks and at most one local MTP layer")
    result = []
    for blocks, is_draft in ((target, False), (draft, True)):
        for block in blocks:
            if getattr(block, "use_hc_sequence_parallel", False):
                raise ValueError("TP projection replay does not support sequence parallelism")
            linear = getattr(block, "linear_attn", None)
            layer = linear.out_proj if linear is not None else block.self_attn.o_proj
            if (
                layer.bias is not None
                or not layer.input_is_parallel
                or not layer.reduce_results
                or not layer.return_bias
                or layer.tp_size != tp.world_size
                or layer.tp_rank != tp.rank_in_group
                or layer.weight.shape != (2048, 4096 // tp.world_size)
                or layer.weight.dtype != torch.float16
                or getattr(layer, "out_dtype", None) not in (None, torch.float16)
                or getattr(layer, "custom_op", None) is not None
                or type(layer.quant_method).__name__
                not in ("AscendUnquantizedLinearMethod", "UnquantizedLinearMethod")
                or "forward" in vars(layer)
            ):
                raise ValueError(f"Not a plain TP Qwen4 attention projection: {getattr(layer, 'prefix', '?')}")
            result.append((layer, is_draft))
    if len({id(p) for p, _ in result}) != len(result):
        raise ValueError("Aliased TP output projection sites")
    return result


def attach(stack, runner, verify):
    from vllm.distributed import get_tp_group
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    tp = get_tp_group()
    if tp.world_size not in (4, 8) or getattr(tp.device_communicator, "quantized_ar", None) is not None:
        raise ValueError("Expected an unquantized TP4 or TP8 group")
    sites = _sites(runner, tp)
    device = torch.device("npu", torch.npu.current_device())
    if any(p.weight.device != device for p, _ in sites):
        raise RuntimeError("All TP projection weights must reside on the current device")
    comm = PyHcclCommunicator(tp.cpu_group, device, library_path="libhccl.so")
    stack.callback(comm.close)
    if not comm.available or comm.disabled or (comm.world_size, comm.rank) != (tp.world_size, tp.rank_in_group):
        raise RuntimeError("Failed to create independent HCCL domain for the local TP group")
    op = ProjectionReplay(comm, verify)
    stack.callback(op.close)
    for layer, is_draft in sites:
        layer.forward = partial(op, layer, layer.forward, is_draft)
        stack.callback(delattr, layer, "forward")
    return op
