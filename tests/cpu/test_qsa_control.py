"""The QSA diagnostic must observe a single live invocation, then use private copies."""

from contextlib import ExitStack
import json
from types import SimpleNamespace

import pytest
import torch

from tools import qsa_control_910a as control, qwen4_drift as drift


class Norm(torch.nn.Module):
    variance_epsilon = 1e-6

    def __init__(self):
        super().__init__()
        self.weight = torch.arange(256).half() / 256

    def forward(self, x):
        t = x.float()
        return (
            t * torch.rsqrt(t.square().mean(-1, keepdim=True) + self.variance_epsilon) * (1 + self.weight.float())
        ).half()


class Attention:
    num_heads, num_kv_heads, head_dim = 2, 1, 256
    use_fused_qsa_prepare = False
    attn_output_gate = True

    def __init__(self):
        self.q_norm, self.k_norm = Norm(), Norm()
        self.indexer = SimpleNamespace(skip_topk=False, token_topk=2048)
        self.impl = SimpleNamespace(scale=1 / 16)
        self.runs = 0

    def _project_qkv_gate(self, qkv, positions):
        qg, k, v = qkv.split((1024, 256, 256), -1)
        q, gate = qg.reshape(-1, 2, 512).chunk(2, -1)
        q = self.q_norm(q).flatten(1)
        k = self.k_norm(k[:, None]).flatten(1)
        q[:, 0].neg_()  # Simulate in-place rotary embedding after the norm hooks.
        return q, k, v, gate.flatten(1)

    def _run_qsa(self, hidden_states, positions, query, key, value, output):
        self.runs += 1
        for i in range(len(query)):
            score = (query[i].float() * key[: i + 1].float()).sum(-1) / 16
            output[i].copy_((score.softmax(0)[:, :, None] * value[: i + 1].float()).sum(0))


def sample(n=5):
    attn = Attention()
    r = drift._Recorder(list(range(n)), 0)
    r.chunks.append(n)
    qkv = torch.randn((n, 1536), generator=torch.Generator().manual_seed(108)).half()
    pos = torch.arange(n)
    r._save("layer.3.qkv_proj", qkv)
    with ExitStack() as hooks:
        control.observe(hooks, attn, r._save, drift._override)
        q, k, v, gate = attn._project_qkv_gate(qkv, pos)
        output = torch.empty((n, 2, 256), dtype=torch.half)
        attn._run_qsa(None, pos, q.view_as(output), k[:, None], v[:, None], output)
        r._save("layer.3.attn.core", output.flatten(1) * gate.sigmoid())
        output.zero_()
    assert "_project_qkv_gate" not in vars(attn) and "_run_qsa" not in vars(attn)
    assert not attn.q_norm._forward_hooks and not attn.k_norm._forward_hooks
    return attn, {k: v.contiguous() for k, v in r.records.items()}


@pytest.mark.parametrize("n", (1, 4, 5, 16))
def test_replay_observes_local_causal_prefix_and_restores_hooks(n):
    attn, records = sample(n)
    original = {k: v.clone() for k, v in records.items()}
    assert torch.equal(records["0.layer.3.qsa.q_norm"][:, 0], -records["0.layer.3.qsa.q"][:, 0])
    report = control.replay(attn, records, repeats=3)
    assert report["rows"] == n and report["repeats"] == 3
    assert len(report["results"]) == 5 + 14 * n and not report["fixed_qk"]
    assert all(v["variants"] == 1 for v in report["results"].values())
    for name in ("gate", "q_norm.module", "k_norm.module", *(f"{i}.out.original" for i in range(n))):
        assert report["results"][name]["matches_live"] == 3
    assert attn.runs == 1 and all(torch.equal(original[k], t) for k, t in records.items())
    json.dumps(report, allow_nan=False)


def test_replay_refuses_wrong_layout_or_history():
    attn, records = sample()
    attn.indexer.skip_topk = True
    with pytest.raises(ValueError, match="dense"):
        control.replay(attn, records, 3)
    attn.indexer.skip_topk = False
    attn._910a_fixed_qk = True
    with pytest.raises(ValueError, match="reduction flags"):
        control.replay(attn, records, 2)
    attn.q_norm._910a_fixed_qk = attn.k_norm._910a_fixed_qk = True
    assert control.replay(attn, records, 2)["fixed_qk"]
    records["0.layer.3.qsa.gate"][0, 0] += 4
    with pytest.raises(ValueError, match="layout"):
        control.replay(attn, records, 2)
    with pytest.raises(ValueError, match="256"):
        control._sum256(torch.zeros(4, 128))
    with pytest.raises(RuntimeError, match="completed baseline"):
        drift.PrefillWorker().check_frozen_qsa()


def test_tree_pairing_and_digest_variants():
    x = torch.randn((3, 2, 256), generator=torch.Generator().manual_seed(83))
    parts = list(x.unbind(-1))
    while len(parts) > 1:
        n = len(parts) // 2
        parts = [parts[i] + parts[i + n] for i in range(n)]
    assert torch.equal(control._sum256(x), parts[0])
    stats = control._stats([x, x, x + 1], x.double(), x)
    assert stats["variants"] == 2 and stats["matches_live"] == 2 and stats["changed"] == x.numel()


def test_qk_only_keeps_original_value_reduction():
    g = torch.Generator().manual_seed(42)
    q = torch.randn(1, 2, 256, generator=g).half()
    k, v = torch.randn(2, 7, 1, 256, generator=g).half()
    scores, prob, summed, rounded = control._prefix(q, k, v, 1 / 16, True, serial_values=False)
    tree = control._prefix(q, k, v, 1 / 16, True)
    assert torch.equal(tree[0], scores) and torch.equal(tree[1], prob)
    assert torch.equal(summed, (prob[..., None] * v.float()[:, :, None]).sum(0))
    assert torch.equal(rounded, summed.half())
