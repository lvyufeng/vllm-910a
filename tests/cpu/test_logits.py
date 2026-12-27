"""Regression tests for the offline numerical comparison and trace hooks."""

import pytest
import torch

from tools.compare_qwen4_logits import compare
from tools.probe import check_output, mtp_counters, mtp_delta, request_sequence
from tools.qwen4_trace import ProbeWorker


def sample():
    return {
        "logits": torch.tensor([[0.0, 3.0, 1.0, 5.0, 2.0], [2.0, 4.0, 0.0, 1.0, 3.0]]),
        "tokens": torch.tensor([3, 1]),
        "prompt_length": torch.tensor(2),
        "input_ids": torch.tensor([1, 2, 3]),
        "layer.0.residual": torch.tensor([[1.0, 2.0], [0.0, 0.0]]),
    }


def test_comparison_detects_drift_and_incompatible_histories():
    ref, candidate = sample(), sample()
    candidate["logits"] += 2  # additive offset changes logits but not the distribution
    report = compare(ref, candidate)
    for step in report["steps"]:
        assert step["centered_cosine"] == pytest.approx(1)
        assert step["logit_mae"] == 2 and step["kl_reference_to_actual"] == pytest.approx(0)
        assert step["top_k_same_order"] and step["worst_layer_cosine"] == 1
    candidate["logits"][1, 2] = 10
    with pytest.raises(ValueError, match="maximum"):
        compare(ref, candidate)
    candidate["tokens"][1] = 2
    step = compare(ref, candidate)["steps"][1]
    assert step["reference_token"] == 1 and step["actual_token"] == 2
    candidate["input_ids"][-1] = 4
    with pytest.raises(ValueError, match="Different input_ids"):
        compare(ref, candidate)
    candidate["input_ids"] = ref["input_ids"]
    candidate["layer.0.residual"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        compare(ref, candidate)


def test_control_request_is_inserted_before_the_last_repeat():
    a, b = [1, 2, 3], [4, 5, 6]
    assert list(request_sequence(a, 3, b)) == [a, a, b, a]
    assert list(request_sequence(a, 2, None)) == [a, a]
    with pytest.raises(ValueError, match="two repeats"):
        list(request_sequence(a, 1, b))
    with pytest.raises(ValueError, match="distinct prompt"):
        list(request_sequence(a, 3, a))


def test_mtp_probe_requires_verification_and_counts_only_this_request():
    from types import SimpleNamespace as NS

    def stats(draft, verified, accepted):
        return mtp_counters(
            [
                NS(name="vllm:spec_decode_num_draft_tokens", value=draft),
                NS(name="vllm:spec_decode_num_verified_tokens", value=verified),
                NS(name="vllm:spec_decode_num_accepted_tokens", value=accepted),
                NS(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[accepted]),
            ]
        )

    before = stats(7, 6, 4)
    delta = mtp_delta(before, stats(11, 9, 6))
    assert delta == {"draft_tokens": 4, "verified_tokens": 3, "accepted_tokens": 2, "rejected_tokens": 1}
    for bad in (before, stats(9, 7, 6), stats(8, 9, 4)):
        with pytest.raises(RuntimeError, match="verification"):
            mtp_delta(before, bad)
    with pytest.raises(RuntimeError, match="Missing"):
        mtp_counters([])


def test_check_output_rejects_missing_and_bad_scores():
    from types import SimpleNamespace as NS

    entry = NS(logprob=-1.0)
    completion = NS(token_ids=[0], finish_reason="length", logprobs=[{0: entry, 1: NS(logprob=-2.0)}])
    assert check_output(completion, 1, True) == [0]
    for invalid in (-4.0, float("nan")):
        entry.logprob = invalid
        with pytest.raises(RuntimeError, match="inconsistent"):
            check_output(completion, 1, True)
    completion.logprobs = None
    with pytest.raises(RuntimeError, match="Missing"):
        check_output(completion, 1, True)


def test_first_decoder_hook_captures_actual_input_and_removes_itself(tmp_path):
    tensors = pytest.importorskip("safetensors.torch")

    class Decoder(torch.nn.Module):
        def forward(self, *, input_ids):
            x = input_ids[:, None].float()
            return x, x * 2, None

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Decoder()])

        def forward(self, ids):
            return self.layers[0](input_ids=ids)[0]

    class Worker(ProbeWorker):
        rank = 0

        def get_model(self):
            return model

    model = torch.nn.Module()
    model.model = Backbone()
    model.logits_processor = torch.nn.Identity()
    worker = Worker()
    worker.start_qwen4_trace()
    for ids in ([1, 2], [3]):
        # Qwen4Exp's compile wrapper can bypass a backbone-level forward hook.
        hidden = model.model.forward(torch.tensor(ids))
        model.logits_processor(hidden[-1:].expand(-1, 5))
    path = tmp_path / "observe.safetensors"
    worker.finish_qwen4_trace(str(path), [1, 2], [3, 4])
    data = tensors.load_file(path)
    assert data["input_ids"].tolist() == [1, 2, 3]
    assert data["layer.0.mlp"].tolist() == [[4], [6]] and data["logits"].shape == (2, 5)
    assert "Step 1" in path.with_suffix(".profile.txt").read_text()
    model.logits_processor(model.model(torch.tensor([4])))
    assert not worker._probe_trace


def test_trace_rejects_wrong_history_and_step_count(tmp_path):
    """Standalone replacement for the old 0.30 reference_steps case.

    The legacy CPU reference model is not part of the vllm-910a release, so
    trace validation is exercised directly with a tiny fake model instead.
    """

    class Decoder(torch.nn.Module):
        def forward(self, *, input_ids):
            x = input_ids[:, None].float()
            return x, x * 2, None

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Decoder()])

        def forward(self, ids):
            return self.layers[0](input_ids=ids)[0]

    model = None

    class Worker(ProbeWorker):
        rank = 0

        def get_model(self):
            return model

    def run(ids_list, prompt, tokens, path):
        nonlocal model
        model = torch.nn.Module()
        model.model = Backbone()
        model.logits_processor = torch.nn.Identity()
        worker = Worker()
        worker.start_qwen4_trace()
        for ids in ids_list:
            hidden = model.model.forward(torch.tensor(ids))
            model.logits_processor(hidden[-1:].expand(-1, 5))
        with pytest.raises(ValueError) as excinfo:
            worker.finish_qwen4_trace(str(path), prompt, tokens)
        return excinfo

    # A different token at the boundary must not be accepted as the forced prefix.
    error = run(([1, 2], [7]), [1, 2], [9, 4], tmp_path / "history.safetensors")
    assert "Unexpected token history" in str(error.value)
    assert not (tmp_path / "history.safetensors").exists()

    error = run(([1, 2],), [1, 2], [9, 4], tmp_path / "steps.safetensors")
    assert "Expected 2 forward passes" in str(error.value)
    assert not (tmp_path / "steps.safetensors").exists()
