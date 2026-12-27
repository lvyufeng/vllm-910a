"""Offline prefill checks use real nn.Module hooks and artificial rank-local values."""

import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tools import probe, qwen4_drift as drift


class Communicator:
    def __init__(self, offset=0):
        self.offset = offset

    def all_reduce(self, input_):
        result = input_.clone()
        result[0, -1] += self.offset
        return result


class Attention(nn.Module):
    def __init__(self, comm, linear):
        super().__init__()
        self.comm = comm
        if linear:
            self.in_proj_qkvz = nn.Identity()
            self.in_proj_ba = nn.Identity()
            self.out_proj = nn.Identity()
        else:
            self.qkv_proj = nn.Identity()
            self.o_proj = nn.Identity()

    def forward(self, hidden_states):
        if hasattr(self, "out_proj"):
            core = self.in_proj_qkvz(hidden_states) + self.in_proj_ba(hidden_states)
            return self.comm.all_reduce(self.out_proj(core))
        return self.comm.all_reduce(self.o_proj(self.qkv_proj(hidden_states)))


class Method:
    def apply(self, x, topk_ids, topk_weights):
        return NS(routed_out=x * topk_weights)


class Dispatcher:
    def __init__(self):
        self.quant_method = Method()

    def _select_experts(self, router_logits):
        return router_logits.topk(2)


class MoE(nn.Module):
    def __init__(self, comm):
        super().__init__()
        self.comm = comm
        self.experts = Dispatcher()

    def forward(self, x):
        w, ids = self.experts._select_experts(router_logits=x)
        local = self.experts.quant_method.apply(x=x, topk_ids=ids, topk_weights=w).routed_out
        return self.comm.all_reduce(local)


class Block(nn.Module):
    use_sequence_parallel = False

    def __init__(self, comm, linear):
        super().__init__()
        if linear:
            self.linear_attn = Attention(comm, True)
            self.ple = nn.Identity()
        else:
            self.self_attn = Attention(comm, False)
        self.mlp = MoE(comm)

    def forward(self, hidden_states, **_kwargs):
        if hasattr(self, "linear_attn"):
            y = self.linear_attn(hidden_states=self.ple(hidden_states))
        else:
            y = self.self_attn(hidden_states=hidden_states)
        return y, self.mlp(y), y[:, :1]


class Processor(nn.Module):
    def forward(self, head, hidden):
        return hidden + 1


def observe(comm, rank, sizes, tokens=(2, 5, 6)):
    layers = [Block(comm, True), Block(comm, False)]
    model = NS(model=NS(layers=layers, use_hc_sequence_parallel=False), logits_processor=Processor())
    recorder = drift._Recorder(tokens, rank)
    with recorder.attach(model, comm):
        start = 0
        for size in sizes:
            pos = torch.arange(start, start + size).expand(3, -1)
            ids = torch.tensor(tokens[start : start + size])
            x = torch.stack([ids.float(), ids.float() - 2], -1)
            for layer in layers:
                _, x, _ = layer(input_ids=ids, positions=pos, hidden_states=x)
            model.logits_processor(None, x[-1:])
            ids.fill_(-1)  # The snapshots cannot alias reusable buffers.
            start += size
    for layer in layers:
        assert not layer._forward_hooks and not layer._forward_pre_hooks
        assert "_select_experts" not in vars(layer.mlp.experts)
        assert "apply" not in vars(layer.mlp.experts.quant_method)
    assert "all_reduce" not in vars(comm)
    return recorder


@pytest.mark.parametrize("chunks", [[3], [2, 1]])
def test_compare_full_or_split_prefill_and_find_first_rank(tmp_path, chunks):
    for rank in range(2):
        reference = observe(Communicator(), rank, chunks).collect(2)
        current = observe(Communicator(offset=rank), rank, chunks).collect(2)
        rows = drift.compare(current, reference)
        assert rows[0]["digest"] == rows[0]["baseline_digest"]
        assert current["0.input_ids"][0] == 2
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps({"rank": rank, "chunks": chunks, "rows": rows}))
    report = drift.summarize_ranks(tmp_path, 2, baseline=False)
    assert report["reductions"] == 4 * len(chunks)
    assert report["first"]["name"] == report["first_rank_disagreement"] == "0.layer.0.tp.0.output"
    assert report["first"]["ranks"] == [1]
    assert report["first"]["index"] == [0, 1]
    with pytest.raises(ValueError, match="comparison mode"):
        drift.summarize_ranks(tmp_path, 2, baseline=True)


def test_split_prefill_rejects_stale_history_and_missing_projection():
    rec = observe(Communicator(), 0, [2, 1])
    rec.records["1.positions"][0, 0] = 1
    with pytest.raises(ValueError, match="positions"):
        rec.collect(2)
    rec.records["1.positions"][0, 0] = 2
    rec.records["0.input_ids"][0] = -1
    with pytest.raises(ValueError, match="history"):
        rec.collect(2)
    rec.records["0.input_ids"][0] = 2
    del rec.records["0.layer.1.qkv_proj"]
    with pytest.raises(ValueError, match="missing|Missing"):
        rec.collect(2)


def test_failed_install_restores_already_attached_hooks_and_methods():
    comm = Communicator()
    layers = [Block(comm, True), Block(comm, False)]
    layers[1].mlp.experts.quant_method.apply = existing = lambda **kw: None
    model = NS(model=NS(layers=layers, use_hc_sequence_parallel=False), logits_processor=Processor())
    with pytest.raises(ValueError, match="instance override"):
        drift._Recorder([1], 0).attach(model, comm)
    for layer in layers:
        assert "_select_experts" not in vars(layer.mlp.experts)
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in layer.modules())
    assert layers[1].mlp.experts.quant_method.apply is existing
    assert "apply" not in vars(layers[0].mlp.experts.quant_method)


def test_different_expert_order_is_not_a_different_set():
    name = "0.layer.2.experts.ids"
    ref = {name: torch.tensor([[0, 2], [4, 6]])}
    rows = drift.compare({name: torch.tensor([[2, 0], [6, 5]])}, ref)
    assert rows[0]["rerouted_rows"] == [1]
    assert rows[0]["changed"] == 4
    assert rows[0]["before"] == 0 and rows[0]["after"] == 2
    assert drift.compare(ref, ref) == [
        {**drift.compare(ref, None)[0], "baseline_digest": rows[0]["baseline_digest"]}
    ]


def test_incompatible_or_nonfinite_samples_are_not_drift():
    a = torch.tensor([1.0])
    with pytest.raises(ValueError, match="order"):
        drift.compare({"a": a, "b": a}, {"b": a, "a": a})
    with pytest.raises(ValueError, match="dtype"):
        drift.compare({"a": a}, {"a": a.half()})
    with pytest.raises(ValueError, match="non-finite"):
        drift.compare({"a": a * float("nan")}, None)


@pytest.mark.parametrize(
    "extra", ["--init-only", "--int8-head lib", "--int8-moe lib", "--max-tokens 2", "--repeat 1"]
)
def test_prefill_cli_rejects_invalid_modes(tmp_path, extra, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--trace-prefill",
            str(tmp_path / "new"),
            "--max-tokens",
            "1",
            "--repeat",
            "2",
            *extra.split(),
        ],
    )
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and "--trace-prefill requires" in capsys.readouterr().err
    assert not (tmp_path / "new").exists()
