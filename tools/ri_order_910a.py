# SPDX-License-Identifier: Apache-2.0
"""Fixed-order local products in the private two-block RI control only.

This is intentionally expensive. The original blocks still own the request,
the pages and the return value. No projection methods or weights are changed.
The FP32 sum tree is a repeatability control, not a reference for vLLM's GEMM
rounding. Routing, GDN and the private collective domain remain live.
"""

import torch
import torch.nn.functional as F


def _tree(terms):
    """Sum the leading power-of-two axis without an implicit reduction."""
    k = len(terms)
    if not k or k & (k - 1) or terms.dtype != torch.float32:
        raise ValueError("Expected a power-of-two FP32 reduction")
    while k > 1:
        k //= 2
        terms = terms[:k] + terms[k:]
    return terms[0]


class _Linear:
    """Freeze only the local shard. Expand BF16 without a lossy FP16 hop."""

    def __init__(self, projection, out, width, *, padding=0, router=False):
        weight = projection.weight
        if router and hasattr(projection, "weight_fp32"):
            weight = projection.weight_fp32
        if (
            getattr(projection, "bias", None) is not None
            or weight.shape != (out + padding, width)
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or width <= 0
            or width & (width - 1)
        ):
            raise ValueError(f"Unexpected ordered projection: {weight.shape}, expected {(out + padding, width)}")
        # Prepare these outside the capture stream. HC alignment rows need
        # not be initialized and must not participate in the dot product.
        host = weight.detach().cpu()[:out].float()
        if not torch.isfinite(host).all():
            raise ValueError("Non-finite ordered projection weight")
        self.matrix = host.T.contiguous().to(device=weight.device, copy=True)
        self.router = router
        self.fp32 = router and weight.dtype == torch.float32

    def __call__(self, x):
        if (
            x.ndim != 2
            or len(x) not in (1, 2)
            or x.shape[1] != len(self.matrix)
            or x.dtype != torch.float16
            or x.device != self.matrix.device
        ):
            raise ValueError("Expected one or two local FP16 rows for the ordered projection")
        y = _tree(x.float().T.contiguous().unsqueeze(2) * self.matrix.unsqueeze(1))
        if not self.fp32:
            y = y.half()
        return y.float() if self.router else y


def _batched(x, weights):
    """One FP16 vector per selected expert; no cached token or route IDs."""
    if weights.ndim != 3 or x.shape != (len(weights), weights.shape[-1]):
        raise ValueError("Mismatched ordered expert operands")
    matrix = weights.permute(2, 0, 1).contiguous().float()
    return _tree(x.float().T.contiguous().unsqueeze(2) * matrix).half()


def _routed(layer, x, weights, ids):
    if len(x) not in (1, 2) or ids.shape != (len(x), 8) or weights.shape != ids.shape:
        raise ValueError("Expected eight routed experts per live row")
    index = ids.long().reshape(-1)
    rows = x[:, None, :].expand(-1, 8, -1).reshape(len(index), x.shape[1])
    gate, up = _batched(rows, layer.w13_weight.index_select(0, index)).chunk(2, dim=-1)
    down = _batched(F.silu(gate) * up, layer.w2_weight.index_select(0, index))
    scaled = down.reshape(len(x), 8, -1) * weights.half().unsqueeze(-1)
    return _tree(scaled.transpose(0, 1).contiguous().float()).half()


class _Mix:
    def __init__(self, hc, owner, *, final=False):
        if (owner.hc_lowrank, owner.hc_count, owner.pad_size) != (256, 4, 0 if final else 12) or (
            owner.use_combine == final
        ):
            raise ValueError("Unexpected HC dimensions in the ordered segment")
        self.hc, self.owner = hc, owner
        self.final = final
        if final:
            self.down = _Linear(owner.input_mix_weight_down, 256, 8192)
        else:
            self.down = _Linear(owner.input_mix_weight_down_block_inject, 260, 8192, padding=12)
        self.up = _Linear(owner.input_mix_weight_up, 8192, 256)

    def components(self, pending, *, combine=None):
        if combine is None:
            hidden, norm = self.hc.hc_combine_norm(
                *pending, self.owner.hc_norm.weight, self.owner.config.rms_norm_eps, 4
            )
        else:
            hidden, norm = combine(pending)
        down = low = self.down(norm)
        injection = None
        if not self.final:
            low, injection = down.split((256, 4), dim=-1)
        activated = self.hc.hc_silu(low, 4)
        gate = self.up(activated)
        return hidden, self.hc.hc_gate_mix(norm, gate, 4), injection, norm, activated, down, gate

    def __call__(self, pending):
        return self.components(pending)[:3]


class _OrderedShared:
    def __init__(self, mlp, tp):
        width = 512 if mlp.replicate_shared_expert else 512 // tp
        shared = mlp.shared_expert
        self.gate_up = _Linear(shared.gate_up_proj, 2 * width, 2048)
        self.down = _Linear(shared.down_proj, 2048, width)
        self.gate = _Linear(shared.expert_gate, 1, 2048)

    def shared(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return torch.sigmoid(self.gate(x)) * self.down(F.silu(gate) * up)


class _OrderedExperts(_OrderedShared):
    def __init__(self, mlp, tp):
        self.mlp = mlp
        self.router = _Linear(mlp.experts.gate, 256, 2048, router=True)
        super().__init__(mlp, tp)

    def __call__(self, x, reduce):
        mlp = self.mlp
        routed = mlp.experts.routed_experts
        weights, ids = routed._select_experts(x, self.router(x), enable_force_load_balance=False)
        local = _routed(routed, x, weights, ids)
        shared = self.shared(x)
        if mlp.replicate_shared_expert:
            return reduce(local) + shared
        return reduce(shared + local)


class _OrderedBlock:
    def __init__(self, block, hc, *, experts=_OrderedExperts):
        attn = block.linear_attn
        tp = attn.tp_size
        if tp not in (4, 8):
            raise ValueError("Ordered control requires TP4/TP8")
        self.attn_mix = _Mix(hc, block.attn_hyper_connection)
        self.mlp_mix = _Mix(hc, block.mlp_hyper_connection)
        self.qkvz = _Linear(attn.in_proj_qkvz, 12288 // tp, 2048)
        self.ba = _Linear(attn.in_proj_ba, 64 // tp, 2048)
        self.out = _Linear(attn.out_proj, 2048, 4096 // tp)
        self.experts = experts(block.mlp, tp)


def ordered_executor(blocks, hc, attention):
    """Construct once per worker. Capture only the two private block bodies."""
    plans = {id(block): _OrderedBlock(block, hc) for block in blocks}

    def execute(block, pending, history, state, reduce):
        plan = plans[id(block)]
        hidden, x, injection = plan.attn_mix(pending)
        core, updates = attention(block.linear_attn, history, state, plan.qkvz(x), plan.ba(x), x.dtype)
        attn = reduce(plan.out(core))
        hidden, x, injection = plan.mlp_mix((hidden, attn, injection))
        return (hidden, plan.experts(x, reduce), injection), updates

    return execute
