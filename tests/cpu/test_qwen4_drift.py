"""Offline prefill checks use real nn.Module hooks and artificial rank-local values."""

import json
import sys
from contextlib import ExitStack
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


class PLE(nn.Module):
    conv_state_len = 3

    def __init__(self):
        super().__init__()
        self.ple_embedding = nn.Identity()
        self.kv_proj = nn.Identity()
        self.state = torch.full((3, self.conv_state_len, 2), float("nan"))
        self.first = True

    def _short_conv_dilated_dispatch(self, *, inputs, residual, outer_residual, metadata, conv_state, conv_weights):
        assert outer_residual is not None
        history = torch.zeros_like(conv_state[1]) if self.first else conv_state[1]
        conv_state[1] = torch.cat((history, inputs))[-self.conv_state_len :]
        residual.add_(1)

    def forward(self, x):
        inputs = self.kv_proj(self.ple_embedding(x))
        gate = inputs.clone()
        metadata = NS(
            num_prefills=int(len(x) > 1),
            num_decodes=int(len(x) == 1),
            spec_sequence_masks=None,
            num_actual_tokens=len(x),
            state_indices_tensor=torch.tensor([1]),
            has_initial_states_p=torch.tensor([not self.first]),
            has_initial_states_d=torch.tensor([not self.first]),
        )
        self._short_conv_dilated_dispatch(
            inputs=inputs,
            residual=gate,
            outer_residual=x,
            metadata=metadata,
            conv_state=self.state,
            conv_weights=None,
        )
        self.first = False
        return gate


class Block(nn.Module):
    use_sequence_parallel = False

    def __init__(self, comm, linear):
        super().__init__()
        if linear:
            self.linear_attn = Attention(comm, True)
            self.ple = PLE()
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


class MergeRunner(Dispatcher):
    def _maybe_reduce_shared_expert_output(self, shared_output, _reduced):
        return shared_output.add_(1)

    def _maybe_fused_muls_add(self, shared_output, fused_output, *, defer_add_input):
        assert defer_add_input is None
        return shared_output + fused_output

    def _maybe_reduce_final_output(self, states, _width, _reduced):
        return states.mul_(2)


def test_detail_copies_before_inplace_merge_and_skips_hc_padding():
    runner = MergeRunner()
    hc = NS(
        input_mix_weight_down_block_inject=nn.Identity(),
        input_mix_weight_up=nn.Identity(),
        hc_lowrank=2,
        hc_count=1,
        pad_size=1,
    )
    rec = drift._Recorder([5], 0, detailed=True)
    rec.chunks.append(1)
    with ExitStack() as hooks:
        rec._observe_merge(hooks, runner, "layer.1.")
        rec._observe_hc(hooks, hc, "layer.1.hc.attn.")
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        low = hc.input_mix_weight_down_block_inject(x)[:, :2]
        routed = hc.input_mix_weight_up(low + 2)
        shared = runner._maybe_reduce_shared_expert_output(torch.ones_like(routed), False)
        states = runner._maybe_fused_muls_add(shared, routed, defer_add_input=None)
        result = runner._maybe_reduce_final_output(states, None, False)
        assert result is states
        x.zero_()
    values = {k.removeprefix("0.layer.1."): v.tolist() for k, v in rec.records.items()}
    assert values == {
        "hc.attn.norm": [[1, 2, 3, 4]],
        "hc.attn.down": [[1, 2]],
        "hc.attn.inject": [[3]],
        "hc.attn.activated": [[3, 4]],
        "hc.attn.gate": [[3, 4]],
        "shared.local": [[1, 1]],
        "merge.shared": [[2, 2]],
        "merge.routed": [[3, 4]],
        "merge.local": [[5, 6]],
        "merge.output": [[10, 12]],
    }
    assert not hc.input_mix_weight_down_block_inject._forward_hooks and not hc.input_mix_weight_up._forward_hooks
    assert not any(name.startswith("_maybe_") for name in vars(runner))


@pytest.mark.parametrize("replica", ["hc.attn.down", "hc.mlp.inject", "shared.input", "shared.gate", "merge.output"])
def test_merge_summary_distinguishes_shards_from_replicas(tmp_path, replica):
    for rank in (0, 1):
        values = {"0.layer.0." + k: torch.tensor([rank]) for k in (*drift._MOE_ROWS, *drift._HC_ROWS)}
        for field in (*drift._HC_ROWS, "shared.input", "shared.gate", "merge.output"):
            if field != replica:
                values["0.layer.0." + field].zero_()
        if not rank:
            values["0.head.logits"] = torch.tensor([0])
        baseline = {name: value.clone() for name, value in values.items()}
        if rank:
            values["0.layer.0.merge.local"].add_(1)
        rows = drift.compare(values, baseline)
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps({"rank": rank, "chunks": [1], "rows": rows}))
    summary = drift.summarize_ranks(tmp_path, 2, baseline=False)
    assert summary["first_rank_disagreement"] == "0.layer.0." + replica
    assert summary["first"]["name"] == "0.layer.0.merge.local" and summary["first"]["ranks"] == [1]
    assert summary["reductions"] == 0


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
    assert "_short_conv_dilated_dispatch" not in vars(layers[0].ple)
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


def test_detailed_trace_requires_hc_and_merge_for_every_chunk():
    rec = observe(Communicator(), 0, [2, 1])
    rec.detailed = True
    for c, size in enumerate(rec.chunks):
        for layer in range(2):
            for field in (*drift._HC_ROWS, *drift._MOE_ROWS):
                rec.records[f"{c}.layer.{layer}.{field}"] = torch.zeros(size, 2)
    rec.collect(2)
    for key in ("0.layer.1.hc.attn.norm", "1.layer.0.merge.local", "1.layer.1.shared.gate_up"):
        saved = rec.records.pop(key)
        with pytest.raises(ValueError, match=key):
            rec.collect(2)
        rec.records[key] = saved


def test_ple_checks_used_state_only_and_saves_gate_before_mutation():
    rec = observe(Communicator(), 0, [2, 1])
    values = rec.collect(2)
    a, b = "0.layer.0.ple.", "1.layer.0.ple."
    assert a + "state_in" not in values
    assert torch.equal(values[a + "gate"], values[a + "kv"])
    assert torch.equal(values[a + "gate"] + 1, values[a + "output"])
    assert torch.equal(values[a + "state_out"], values[b + "state_in"])
    rec.records[b + "state_in"][0, 0] += 2
    with pytest.raises(ValueError, match="discontinuity"):
        rec.collect(2)
    rec.records[b + "state_in"][0, 0] -= 2
    rec.records[b + "state_out"][-1, -1] += 3
    with pytest.raises(ValueError, match="state write"):
        rec.collect(2)


def test_ple_replicated_projection_precedes_conv_in_summary(tmp_path):
    for rank in (0, 1):
        values = observe(Communicator(), rank, [3]).collect(2)
        if rank:
            values["0.layer.0.ple.kv"][0, 1] += 1
        rows = drift.compare(values, None)
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps({"rank": rank, "chunks": [3], "rows": rows}))
    result = drift.summarize_ranks(tmp_path, 2, baseline=True)
    assert result["first_rank_disagreement"] == "0.layer.0.ple.kv"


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
    assert "_short_conv_dilated_dispatch" not in vars(layers[0].ple)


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


class LinearMethod:
    def apply(self, layer, x, bias=None):
        assert bias is None
        self.last = x
        return x[:, :1536].contiguous()


def projection():
    return NS(
        quant_method=LinearMethod(),
        weight=torch.empty((1536, 2048), dtype=torch.float16, device="meta"),
        bias=None,
        tp_size=8,
        gather_output=False,
        custom_op=None,
    )


def test_projection_changes_only_local_gemm_and_restores_on_error():
    layer, other = projection(), projection()
    sizes = []
    with pytest.raises(RuntimeError, match="generation failed"), ExitStack() as stack:
        drift._pad_projection(stack, layer, LinearMethod, sizes)
        for n in (4, 1, 16):
            x = torch.ones(n, 2048, dtype=torch.float16)
            y = layer.quant_method.apply(layer, x, bias=None)
            assert torch.equal(y, x[:, :1536])
            assert layer.quant_method.last.shape == (64, 2048)
            assert not layer.quant_method.last[n:].count_nonzero()
            other.quant_method.apply(other, x)
            assert other.quant_method.last is x
        with pytest.raises(ValueError, match="owner"):
            layer.quant_method.apply(other, x)
        with pytest.raises(ValueError, match="1..16"):
            layer.quant_method.apply(layer, x.float())
        with pytest.raises(ValueError, match="instance override"):
            drift._pad_projection(stack, layer, LinearMethod, [])
        raise RuntimeError("generation failed")
    assert sizes == [4, 1, 16] and "apply" not in vars(layer.quant_method)


@pytest.mark.parametrize(
    "attr,value", [("bias", 1), ("tp_size", 4), ("custom_op", object()), ("gather_output", True)]
)
def test_projection_refuses_other_paths(attr, value):
    layer = projection()
    setattr(layer, attr, value)
    with ExitStack() as stack, pytest.raises(ValueError, match="plain bias-free"):
        drift._pad_projection(stack, layer, LinearMethod, [])
    assert "apply" not in vars(layer.quant_method)


def test_projection_counts_must_match_chunks_and_all_ranks(tmp_path):
    rec = observe(Communicator(), 0, [2, 1])
    rec.pad_method = LinearMethod
    rec.padded = {0: [2]}
    with pytest.raises(ValueError, match="coverage"):
        rec.collect(2)
    chunks = [4, 1]
    padded = {str(i): chunks for i in range(40) if i % 4 != 3}
    for rank in range(8):
        rows = [{"name": "0.input_ids", "digest": "same"}]
        if not rank:
            rows.append({"name": "1.head.logits"})
        report = {"rank": rank, "chunks": chunks, "padded_qkvz": padded, "rows": rows}
        path = tmp_path / f"rank-{rank}.json"
        path.write_text(json.dumps(report))
    assert drift.summarize_ranks(tmp_path, 8, baseline=True, pad_qkvz=True)["padded_qkvz_layers"] == 30
    with pytest.raises(ValueError, match="Unexpected QKVZ"):
        drift.summarize_ranks(tmp_path, 8, baseline=True)
    padded["0"] = [64, 64]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Inconsistent QKVZ"):
        drift.summarize_ranks(tmp_path, 8, baseline=True, pad_qkvz=True)


@pytest.mark.parametrize("extra", [[], ["--trace-prefill", "unused", "--tp-size", "4"]])
def test_projection_cli_requires_tp8_prefill(tmp_path, extra, monkeypatch, capsys):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(sys, "argv", ["probe", "--model", str(tmp_path), "--pad-qkvz", *extra])
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and "--pad-qkvz requires" in capsys.readouterr().err
