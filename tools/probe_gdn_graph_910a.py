# SPDX-License-Identifier: Apache-2.0
"""Verify one explicit model-RI GDN step with dynamic state-slot masks on 910A.

The graph owns one fixed-address, three-slot FP32 SSM state. Slot 0 is the
NULL slot: the graph never reads or writes it. Slots 1 and 2 are selected per
step by a device mask that the host only copies into the graph's fixed mask
buffer; an all-false mask is an empty step. Every recorded tensor is held by
the graph object and all intermediates use preallocated buffers.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch

if __package__:
    from .probe_gdn_910a import load_inputs, stages
    from .probe_graph_910a import _Acl, model_ri
else:
    from probe_gdn_910a import load_inputs, stages
    from probe_graph_910a import _Acl, model_ri

NULL_SLOT = 0
ACTIVE_SLOTS = (1, 2)
SLOT_PATTERN = (1, None, 2, 1, 2, None, 2, 1, None)


def _validate_slot(slot):
    if slot is None:
        return
    if not isinstance(slot, int) or isinstance(slot, bool) or slot not in ACTIVE_SLOTS:
        raise ValueError(f"GDN graph only accepts active slots 1/2 or None, got {slot!r}")


def _validate_tolerance(atol, rtol):
    if not math.isfinite(atol) or not math.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError(f"atol and rtol must be finite and nonnegative, got {atol!r} and {rtol!r}")


def _validate_state_inputs(state, q, k, v, decay, beta):
    if not isinstance(state, torch.Tensor) or state.ndim != 4:
        raise ValueError("expected a [3, heads, dv, dk] FP32 GDN state")
    slots, heads, dv, dk = state.shape
    if slots != 3 or state.dtype != torch.float32 or not state.numel():
        raise ValueError("expected a nonempty [3, heads, dv, dk] FP32 GDN state")
    expected = {
        "q": (q, (heads, dk)),
        "k": (k, (heads, dk)),
        "v": (v, (heads, dv)),
        "decay": (decay, (heads,)),
        "beta": (beta, (heads,)),
    }
    for name, (tensor, shape) in expected.items():
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"expected {name} with shape {shape}")
        if tensor.dtype != torch.float32 or tensor.device != state.device:
            raise ValueError(f"{name} must be FP32 on {state.device}")


class GdnStepGraph:
    """Own all operands of one recorded GDN delta-rule step."""

    def __init__(self, state, q, k, v, decay, beta):
        _validate_state_inputs(state, q, k, v, decay, beta)
        self.device = state.device
        self.state = state.detach().clone().contiguous()
        self.q = q.detach().clone().contiguous()
        self.k = k.detach().clone().contiguous()
        self.v = v.detach().clone().contiguous()
        self.decay = decay.detach().clone().contiguous()
        self.beta = beta.detach().clone().contiguous()
        _, heads, dv, dk = self.state.shape
        self.heads, self.dv, self.dk = heads, dv, dk
        # The legacy dav-c100 Select kernel rejects broadcast conditions.
        # Every plane is uniformly true or false. Materialize them before replay.
        self.mask = torch.zeros_like(self.state, dtype=torch.bool)
        self._mask_host = torch.zeros(self.state.shape, dtype=torch.bool, device="cpu")
        self.active = torch.zeros((heads, dv, dk), dtype=torch.bool, device=self.device)
        self.output_mask = self.active.flatten()[: heads * dv].view(heads, dv)
        self.zero_state = torch.zeros((heads, dv, dk), dtype=torch.float32, device=self.device)
        self.zero_out = torch.zeros((heads, dv), dtype=torch.float32, device=self.device)
        self.selected = torch.empty_like(self.zero_state)
        self.selected_alt = torch.empty_like(self.zero_state)
        self.new_state = torch.empty_like(self.zero_state)
        self.gated_state = torch.empty_like(self.zero_state)
        self.prod = torch.empty_like(self.zero_state)
        self.outer = torch.empty_like(self.zero_state)
        self.sum_k = torch.empty((heads, dv), dtype=torch.float32, device=self.device)
        self.delta = torch.empty((heads, dv), dtype=torch.float32, device=self.device)
        self.out_tmp = torch.empty((heads, dv), dtype=torch.float32, device=self.device)
        self.out = torch.empty((heads, dv), dtype=torch.float32, device=self.device)
        self.candidate = torch.empty((2, heads, dv, dk), dtype=torch.float32, device=self.device)
        # Keep every base tensor (not just views) alive until graph destruction.
        self.buffers = (
            self.state,
            self.q,
            self.k,
            self.v,
            self.decay,
            self.beta,
            self.mask,
            self.active,
            self.zero_state,
            self.zero_out,
            self.selected,
            self.selected_alt,
            self.new_state,
            self.gated_state,
            self.prod,
            self.outer,
            self.sum_k,
            self.delta,
            self.out_tmp,
            self.out,
            self.candidate,
        )

    def set_slot(self, slot):
        _validate_slot(slot)
        self._mask_host.zero_()
        if slot is not None:
            self._mask_host[slot] = True
        self.mask.copy_(self._mask_host)

    def configure(self, slot, q, k, v, decay, beta):
        _validate_state_inputs(self.state, q, k, v, decay, beta)
        self.set_slot(slot)
        self.q.copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)
        self.decay.copy_(decay)
        self.beta.copy_(beta)

    def run(self):
        """Run one preallocated step in place; all outputs live in fixed buffers."""
        mask, state = self.mask, self.state
        torch.where(mask[2], state[2], self.zero_state, out=self.selected_alt)
        torch.where(mask[1], state[1], self.selected_alt, out=self.selected)
        torch.mul(self.selected, self.decay.unsqueeze(1).unsqueeze(2), out=self.new_state)
        torch.mul(self.new_state, self.k.unsqueeze(1), out=self.prod)
        torch.sum(self.prod, dim=-1, out=self.sum_k)
        torch.sub(self.v, self.sum_k, out=self.delta)
        self.delta.mul_(self.beta.unsqueeze(1))
        torch.mul(self.delta.unsqueeze(-1), self.k.unsqueeze(1), out=self.outer)
        self.new_state.add_(self.outer)
        torch.logical_or(mask[1], mask[2], out=self.active)
        torch.where(self.active, self.new_state, self.selected, out=self.gated_state)
        torch.mul(self.gated_state, self.q.unsqueeze(1), out=self.prod)
        torch.sum(self.prod, dim=-1, out=self.out_tmp)
        torch.where(self.output_mask, self.out_tmp, self.zero_out, out=self.out)
        torch.where(mask[1], self.gated_state, state[1], out=self.candidate[0])
        torch.where(mask[2], self.gated_state, state[2], out=self.candidate[1])
        state[1:].copy_(self.candidate)


def _external_stream(handle):
    return torch.npu.stream(torch.npu.ExternalStream(handle))


def _bitwise_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left = left.detach().cpu().contiguous().view(torch.uint8)
    right = right.detach().cpu().contiguous().view(torch.uint8)
    return torch.equal(left, right)


def _check_close(got, expected, atol, rtol, what):
    _validate_tolerance(atol, rtol)
    if got.shape != expected.shape or got.dtype != expected.dtype:
        raise AssertionError(f"{what}: shape/dtype mismatch")
    got_f = got.detach().cpu().float()
    expected_f = expected.detach().cpu().float()
    if not torch.isfinite(got_f).all() or not torch.isfinite(expected_f).all():
        raise AssertionError(f"{what}: non-finite GDN graph result")
    diff = (got_f - expected_f).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    max_rel = float((diff / expected_f.abs().clamp_min(1e-12)).max()) if diff.numel() else 0.0
    bad = diff > atol + rtol * expected_f.abs()
    if bad.any():
        raise AssertionError(f"{what}: max_abs={max_abs:.6g} max_rel={max_rel:.6g} (atol={atol:g}, rtol={rtol:g})")
    return max_abs, max_rel


def _exact_zero(tensor):
    if not tensor.numel():
        return True
    host = tensor.detach().cpu().contiguous().view(torch.uint8)
    return not host.any().item()


def verify_gdn_steps(gdn, state, steps, execution, *, atol=1e-5, rtol=1e-4, reloads=None, observe=None):
    """Replay an isolated graph. Optional segment boundaries reload one lane.

    ``observe`` sees only host copies of active outputs, never device storage.
    """
    steps = list(steps)
    if not steps:
        raise ValueError("expected at least one GDN step")
    _validate_tolerance(atol, rtol)
    for step in steps:
        if len(step) != 6:
            raise ValueError("each GDN step must be (slot, q, k, v, decay, beta)")
        _validate_slot(step[0])
        _validate_state_inputs(state, *step[1:])
    reloads = {} if reloads is None else reloads
    for index, value in reloads.items():
        if type(index) is not int or not 0 <= index < len(steps) or steps[index][0] is None:
            raise ValueError("a GDN reload must target an active step")
        if value.shape != state.shape[1:] or value.dtype != state.dtype or value.device != state.device:
            raise ValueError("a GDN reload must match one FP32 state lane")

    # Build every eager oracle before recording, so no eager device temporary
    # can be freed and reused under the recorded graph's static addresses.
    reference_state = state.detach().clone()
    expected = []
    for index, (slot, q, k, v, decay, beta) in enumerate(steps):
        if slot is None:
            expected.append((None, None))
        else:
            if index in reloads:
                reference_state[slot].copy_(reloads[index])
            eager = gdn._ssm_run(
                reference_state[slot],
                q[None],
                k[None],
                v[None],
                decay[None],
                beta[None],
            )
            expected.append((eager[0].detach().cpu().clone(), reference_state[slot].detach().cpu().clone()))
            del eager
    del reference_state
    execution.synchronize()

    first_slot, first_q, first_k, first_v, first_decay, first_beta = steps[0]
    graph = GdnStepGraph(state, first_q, first_k, first_v, first_decay, first_beta)
    initial = graph.state.detach().clone()

    def record(handle):
        with _external_stream(handle):
            graph.run()

    # Warm the op paths on the original stream before recording fixed addresses.
    graph.configure(first_slot, first_q, first_k, first_v, first_decay, first_beta)
    graph.run()
    execution.synchronize()

    graph.state.copy_(initial)
    graph.out.zero_()
    execution.synchronize()

    per_step = []
    output_max_abs = output_max_rel = 0.0
    state_max_abs = state_max_rel = 0.0
    empty_steps = 0
    with model_ri(_Acl(), record, execution) as replay:
        # Do not depend on whether recording itself modifies outputs or state.
        graph.state.copy_(initial)
        graph.out.zero_()
        execution.synchronize()
        for index, (slot, q, k, v, decay, beta) in enumerate(steps):
            expected_out, expected_state = expected[index]
            before_state = graph.state.detach().cpu().clone()
            if index in reloads:
                graph.state[slot].copy_(reloads[index])
            graph.configure(slot, q, k, v, decay, beta)
            graph.out.fill_(-1024)
            execution.synchronize()
            replay()
            execution.synchronize()
            got_out = graph.out.detach().cpu().clone()
            got_state = graph.state.detach().cpu().clone()

            for other in (NULL_SLOT, *ACTIVE_SLOTS):
                if other == slot:
                    continue
                if not _bitwise_equal(got_state[other], before_state[other]):
                    raise AssertionError(
                        f"step {index}: unselected GDN state slot {other} changed while slot {slot!r} was selected"
                    )
            if slot is None:
                empty_steps += 1
                if not _exact_zero(got_out):
                    raise AssertionError(f"step {index}: empty step output is not exact zero")
                out_abs = out_rel = 0.0
                state_abs = state_rel = 0.0
            else:
                out_abs, out_rel = _check_close(got_out, expected_out, atol, rtol, f"step {index} output")
                state_abs, state_rel = _check_close(
                    got_state[slot], expected_state, atol, rtol, f"step {index} state slot {slot}"
                )
                if observe is not None:
                    observe(index, got_out, got_state[slot].clone())
            output_max_abs = max(output_max_abs, out_abs)
            output_max_rel = max(output_max_rel, out_rel)
            state_max_abs = max(state_max_abs, state_abs)
            state_max_rel = max(state_max_rel, state_rel)
            per_step.append(
                {
                    "index": index,
                    "slot": slot,
                    "output_max_abs": out_abs,
                    "output_max_rel": out_rel,
                    "state_max_abs": state_abs,
                    "state_max_rel": state_rel,
                }
            )
    return {
        "steps": len(steps),
        "empty_steps": empty_steps,
        "atol": atol,
        "rtol": rtol,
        "output_max_abs": output_max_abs,
        "output_max_rel": output_max_rel,
        "state_max_abs": state_max_abs,
        "state_max_rel": state_max_rel,
        "unselected_bitwise_unchanged": True,
        "empty_output_exact_zero": True,
        "per_step": per_step,
    }


def _initial_state(sample, seed=910, null_sentinel=-777.25):
    heads, dv, dk = sample["state"].shape
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = (torch.randn((3, heads, dv, dk), generator=generator) * 0.05).to(torch.float32)
    values[NULL_SLOT].fill_(null_sentinel)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 before starting the explicit model-RI process")
    if not math.isfinite(args.atol) or not math.isfinite(args.rtol) or args.atol < 0 or args.rtol < 0:
        parser.error("--atol and --rtol must be finite and nonnegative")

    from check_environment import check

    check(device=True)
    import torch_npu

    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.models.qwen4_exp import hc_910a as hc

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated 910A with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    layer, h, packed, ba = load_inputs(args.model, args.rank, hc)
    rows = min(len(packed), 5)
    sample = stages(gdn, layer, packed[:rows], ba[:rows])
    state = _initial_state(sample).to(sample["state"].device)
    steps = []
    for index, slot in enumerate(SLOT_PATTERN):
        row = index % rows
        steps.append(
            (
                slot,
                sample["q"][row],
                sample["k"][row],
                sample["v"][row],
                sample["decay"][row],
                sample["beta"][row],
            )
        )
    execution = torch.npu.current_stream()
    report = verify_gdn_steps(gdn, state, steps, execution, atol=args.atol, rtol=args.rtol)
    report.update(
        rank=args.rank,
        pattern=[0 if slot is None else slot for slot in SLOT_PATTERN],
        input_rows=rows,
        null_sentinel=-777.25,
    )
    print("GDN_GRAPH_OK", json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
