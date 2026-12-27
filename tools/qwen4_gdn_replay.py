"""Read-only layer-0 GDN cache samples for the offline AR/k=1 probe.

Never give a recorded graph pointers into vLLM's cache. Capture only the
selected windows while running eager, and verify after all requests finish.
"""

from dataclasses import dataclass

import torch

if __package__:
    from .probe_gdn_graph_910a import _bitwise_equal, verify_gdn_steps
else:
    from probe_gdn_graph_910a import _bitwise_equal, verify_gdn_steps


@dataclass
class Sample:
    slots: tuple[int, ...]
    initial: bool
    offset: int
    conv_in: torch.Tensor
    state_in: torch.Tensor
    inputs: tuple[torch.Tensor, ...]
    conv_out: torch.Tensor
    states: tuple[torch.Tensor, ...]
    core: torch.Tensor


def _copy(tensor):
    return tensor.detach().clone(memory_format=torch.contiguous_format)


def _selection(gdn, md, num_slots):
    n = md.num_actual_tokens
    if not 1 <= n <= 16 or md.num_prefills + md.num_decodes + md.num_spec_decodes != 1:
        raise ValueError("GDN replay requires one live short request")
    if not md.num_spec_decodes:
        [(start, end, slot, initial)] = gdn._segments(md, num_slots)
        if start != 0 or end != n or type(slot) is not int:
            raise ValueError("Invalid non-spec GDN segment")
        return (slot,), bool(initial), 0
    if (
        n not in (1, 2)
        or md.num_spec_decode_tokens != n
        or md.spec_query_start_loc.tolist() != [0, n]
        or tuple(md.spec_state_indices_tensor.shape) != (1, 2)
    ):
        raise ValueError("Expected a single k=1 verification span")
    slots = tuple(md.spec_state_indices_tensor[0].tolist())
    if len(set(slots)) != 2 or any(type(s) is not int or not 0 < s < num_slots for s in slots):
        raise ValueError("Invalid speculative GDN slots")
    [resume] = md.num_accepted_tokens.reshape(-1).tolist()
    if type(resume) is not int or resume not in (1, 2):
        raise ValueError("Invalid GDN resume count")
    return slots, True, resume - 1


def attach(stack, layer, gdn, metadata):
    """Install on one instance, preserving the original custom-op boundary."""
    if "_forward_core" in vars(layer):
        raise ValueError("Refusing to overwrite a GDN instance override")
    original = layer._forward_core
    records = []

    def sample(mixed_qkv, b, a, core_attn_out, z=None):
        md = metadata()
        conv, ssm = layer.kv_cache
        slots, initial, offset = _selection(gdn, md, len(ssm))
        if initial != bool(records):
            raise ValueError("GDN initial-state flag disagrees with request boundary")
        n, keep = md.num_actual_tokens, layer.conv_kernel_size - 1
        if z is None or any(len(t) != n for t in (mixed_qkv, b, a, z, core_attn_out)) or len(records) >= 34:
            raise ValueError("Unexpected padding, missing gate or excessive GDN samples")
        window = gdn._conv_layout(layer, conv, ssm, mixed_qkv.shape[1])[slots[0]]
        spec = len(slots) == 2
        if spec and len(window) != keep + 1:
            raise ValueError("Expected a wide speculative convolution window")
        history = window[offset : offset + keep]
        selected = ssm[slots[offset]]
        # A fresh prefill must not inspect the previous owner's bytes.
        conv_in = _copy(history) if initial else torch.zeros_like(history)
        state_in = _copy(selected) if initial else torch.zeros_like(selected)
        inputs = tuple(_copy(t) for t in (mixed_qkv, b, a, z))
        result = original(mixed_qkv, b, a, core_attn_out, z=z)
        written = keep + n - 1 if spec else keep
        records.append(
            Sample(
                slots,
                initial,
                offset,
                conv_in,
                state_in,
                inputs,
                _copy(window[:written]),
                tuple(_copy(ssm[s]) for s in slots[:n]),
                _copy(core_attn_out),
            )
        )
        return result

    layer._forward_core = sample
    stack.callback(delattr, layer, "_forward_core")
    return records


def attach_target(stack, layer):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.attention import gdn_910a
    from vllm_ascend.attention.gdn import _host_gdn_metadata

    def metadata():
        ctx = get_forward_context()
        return _host_gdn_metadata(ctx.attn_metadata[layer.prefix], ctx)

    return attach(stack, layer, gdn_910a, metadata)


def schedule(report):
    """Use the checked sampler history, not a guess from the page IDs."""
    return {
        "extra": report["extra_worker_steps"],
        "steps": [(len(e["ids"]), e["before"]["resume"], e["drafts"]) for e in report["steps"]],
    }


def _equal(got, expected, name):
    if not _bitwise_equal(got, expected):
        raise AssertionError(f"GDN mismatch: {name}")


def _check_segment(sample, event, previous):
    n, resume, drafts = event
    spec = len(sample.slots) == 2
    if (
        len(sample.core) != n
        or len(sample.states) != (n if spec else 1)
        or drafts not in (0, 1)
        or (drafts and not spec)
        or (spec and n != drafts + 1)
    ):
        raise ValueError("GDN span disagrees with sampler")
    if sample.initial != (previous is not None):
        raise ValueError("GDN initial-state flag disagrees with request boundary")
    if spec and sample.offset != resume - 1:
        raise ValueError("GDN slot selection disagrees with sampler resume")
    if previous is None:
        if resume != 1:
            raise ValueError("Invalid initial GDN resume")
        _equal(sample.conv_in, torch.zeros_like(sample.conv_in), "fresh convolution history")
        _equal(sample.state_in, torch.zeros_like(sample.state_in), "fresh SSM history")
        return
    if not 1 <= resume <= len(previous.states):
        raise ValueError("Requested GDN state was never written")
    offset = resume - 1
    _equal(sample.state_in, previous.states[offset], "resumed SSM history")
    _equal(sample.conv_in, previous.conv_out[offset : offset + len(sample.conv_in)], "resumed convolution history")


@torch.inference_mode()
def replay_requests(gdn, layer, requests, plans, stream):
    """Compare real writes, including both k=1 columns, against one isolated graph."""
    if not requests or len(requests) != len(plans):
        raise ValueError("Missing GDN requests")
    steps, reloads, segments, layout = [], {}, [], []
    for index, (records, plan) in enumerate(zip(requests, plans, strict=True)):
        count = len(plan["steps"])
        if not count or plan["extra"] < 0 or len(records) != count + plan["extra"]:
            raise ValueError("GDN observations disagree with worker step count")
        previous = None
        lane = 1 + index % 2
        spans = []
        for sample, event in zip(records[:count], plan["steps"], strict=True):
            _check_segment(sample, event, previous)
            n, resume, _ = event
            qkv, b, a, _ = sample.inputs
            window, y = gdn._conv_output(layer, gdn._conv_module(layer), sample.conv_in, qkv, n)
            _equal(sample.conv_out, window[1:] if len(sample.slots) == 2 else window[n:], "convolution write")
            heads, dv, dk = sample.state_in.shape
            prepared = gdn._prepare_qkv(
                layer,
                y,
                b.reshape(n, heads),
                a.reshape(n, heads),
                heads,
                layer.num_k_heads // layer.tp_size,
                dk,
                dv,
            )
            start = len(steps)
            # Carry full-precision state on the graph. A rejection selects
            # the first write, not the graph's speculative second write.
            if previous is None or resume != len(previous.states) or sample.state_in.dtype != torch.float32:
                reloads[start] = sample.state_in.float()
            steps.extend((lane, *row) for row in zip(*prepared, strict=True))
            segments.append((start, sample))
            spans.append([n, list(sample.slots), sample.offset, len(sample.states)])
            previous = sample
        layout.append(spans)
        steps.append((None, *steps[-1][1:]))  # synthetic empty barrier, not a scheduler event

    outputs, states = {}, {}

    def observe(i, out, state):
        outputs[i], states[i] = out, state

    template = requests[0][0].state_in
    scratch = torch.full((3, *template.shape), -777.25, dtype=torch.float32, device=template.device)
    stats = verify_gdn_steps(gdn, scratch, steps, stream, atol=0, rtol=0, reloads=reloads, observe=observe)
    writes = 0
    for start, sample in segments:
        n = len(sample.core)
        for column, actual in enumerate(sample.states):
            predicted = states[start + (n - 1 if len(sample.slots) == 1 else column)]
            _equal(predicted.to(actual.dtype), actual, "stored SSM column")
            writes += 1
        raw = torch.stack([outputs[i] for i in range(start, start + n)]).to(template.device)
        gated = gdn._gated_norm(layer.norm, raw, sample.inputs[3].reshape_as(raw))
        _equal(gated.to(sample.core.dtype).reshape_as(sample.core), sample.core, "gated core output")
    return dict(
        layout=layout, rows=len(outputs), state_writes=writes, empty=stats["empty_steps"], reloads=len(reloads)
    )
