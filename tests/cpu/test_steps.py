"""Drive the step observer with the real v2 eager sampler and state transitions."""

import json
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from safetensors.torch import load_file

from tools.compare_qwen4_logits import compare, compare_shared_prefix
from tools.qwen4_steps import StepWorker, checked_trace

spec = load_overlay("worker/v2/sample/spec_910a.py")
batch_ops = load_overlay("worker/v2/batch_910a.py")
PROMPT = [0, 1, 2]
OUTPUT = [3, 4, 5, 6, 7]
METRICS = {"draft_tokens": 3, "verified_tokens": 3, "accepted_tokens": 2, "rejected_tokens": 1}


class Runner:
    def __init__(self):
        self.req_states = NS(
            total_len=NS(gpu=torch.tensor([len(PROMPT)])),
            num_computed_tokens=NS(gpu=torch.zeros(1, dtype=torch.int32)),
            last_sampled_tokens=torch.zeros(1, 1, dtype=torch.long),
            all_token_ids=NS(gpu=torch.tensor([PROMPT + [-1] * 10])),
        )
        self.model_state = NS(num_accepted_tokens_gpu=torch.ones(1, dtype=torch.int32))
        self.model = NS(logits_processor=torch.nn.Identity())

    def get_model(self):
        return self.model

    def sample(self, hidden, input_batch, grammar):
        logits = self.model.logits_processor(hidden)
        b = input_batch
        if b.num_draft_tokens:
            mapping = torch.zeros(2, dtype=torch.long)
            local = torch.arange(2)
            draft, pos = spec.gather_draft_sampled(
                b.input_ids, b.positions, b.logits_indices, mapping, local, torch.tensor([len(PROMPT)])
            )
            sampled, count = spec.rejection_sample(
                logits,
                None,
                draft,
                torch.tensor([0, 2]),
                pos,
                b.idx_mapping,
                mapping,
                local,
                torch.zeros(1),
                torch.zeros(1),
                1,
            )
            rejected = 2 - count
        else:
            sampled = logits.argmax(-1).view(1, 1)
            count = torch.tensor([int(b.positions[-1] >= len(PROMPT) - 1)])
            rejected = torch.zeros_like(count)
        # The observer must have copied the raw scores before any in-place masking.
        logits.fill_(-1)
        return NS(sampled_token_ids=sampled), count, rejected

    def postprocess_sampled(self, idx, ids, n, rejected, qsl):
        state = self.req_states
        batch_ops.post_update(
            idx,
            state.num_computed_tokens.gpu,
            state.last_sampled_tokens,
            None,
            ids,
            n,
            rejected,
            qsl,
            state.all_token_ids.gpu,
            state.total_len.gpu,
        )
        batch_ops.update_num_accepted(idx, n, self.model_state.num_accepted_tokens_gpu)


class Worker(StepWorker):
    rank = 0

    def __init__(self):
        self.model_runner = Runner()


def step(runner, ids, winners):
    start = int(runner.req_states.num_computed_tokens.gpu[0])
    b = NS(
        num_reqs=1,
        idx_mapping=torch.tensor([0]),
        num_tokens=len(ids),
        input_ids=torch.tensor(ids),
        positions=torch.arange(start, start + len(ids)),
        num_draft_tokens=len(winners) - 1,
        logits_indices=torch.arange(len(ids) - len(winners), len(ids)),
    )
    scores = torch.nn.functional.one_hot(torch.tensor(winners), 10).float() * 4
    out, n, rejected = runner.sample(scores, b, None)
    runner.postprocess_sampled(b.idx_mapping, out.sampled_token_ids, n, rejected, torch.tensor([0, len(ids)]))
    # A separate invocation by the drafter must never count as a target row.
    runner.model.logits_processor(torch.zeros(1, 10))
    b.input_ids.fill_(-1)
    b.positions.fill_(-1)


def replay():
    worker = Worker()
    worker.start_qwen4_steps()
    runner = worker.model_runner
    step(runner, PROMPT, [3])
    step(runner, [3, 4], [4, 5])  # accepted, return draft + bonus
    step(runner, [5, 9], [6, 0])  # rejected: do not retain draft 9 or its bonus score
    step(runner, [6, 7], [7, 8])  # accepted, last bonus clipped by length stop
    return worker


def test_exact_history_and_clipped_bonus(tmp_path):
    worker = replay()
    runner = worker.model_runner
    path = tmp_path / "run-001.safetensors"
    worker.finish_qwen4_steps(str(path), PROMPT, OUTPUT, METRICS)
    report = json.loads(path.with_suffix(".json").read_text())
    data = load_file(path)
    assert data["tokens"].tolist() == data["logits"].argmax(-1).tolist() == OUTPUT
    assert data["input_ids"].tolist() == PROMPT + OUTPUT[:-1]
    assert report["metrics"] == METRICS
    assert [e["decision"] for e in report["steps"]] == ["target", "accept", "reject", "accept"]
    assert [e["before"]["resume"] for e in report["steps"]] == [1, 1, 2, 1]
    assert [e["visible"] for e in report["steps"]] == [1, 2, 1, 1]
    assert report["steps"][2]["ids"] == [5, 9]
    assert report["steps"][3]["positions"] == [6, 7]
    assert runner.req_states.all_token_ids.gpu[0, :9].tolist() == PROMPT + OUTPUT + [8]
    assert not runner.model.logits_processor._forward_hooks
    assert "sample" not in vars(runner) and "postprocess_sampled" not in vars(runner)
    assert not worker._step_records


def test_ar_and_split_prefill_keep_only_predictive_rows():
    worker = Worker()
    worker.start_qwen4_steps()
    runner = worker.model_runner
    step(runner, PROMPT[:2], [9])
    step(runner, PROMPT[2:], [3])
    step(runner, [3], [4])
    step(runner, [4], [5])  # async execution beyond scheduler stop
    report, data = checked_trace(worker._step_records, PROMPT, [3, 4])
    assert report["extra_worker_steps"] == 1
    assert [e["decision"] for e in report["steps"]] == ["chunk", "target", "target"]
    assert data["logits"].argmax(-1).tolist() == [3, 4]
    worker.finish_qwen4_steps()


def test_handoff_checks_start_position_and_keeps_entire_prompt(tmp_path):
    worker = Worker()
    worker.start_qwen4_steps()
    runner = worker.model_runner
    runner.req_states.num_computed_tokens.gpu.fill_(2)
    step(runner, PROMPT[-1:], [3])
    step(runner, [3], [4])
    for cached, reason in [(0, "stale position"), (1, "N-1"), (3, "N-1")]:
        with pytest.raises(ValueError, match=reason):
            checked_trace(worker._step_records, PROMPT, [3, 4], cached=cached)
    with pytest.raises(ValueError, match="N-1"):
        checked_trace(worker._step_records, PROMPT, [3, 4], METRICS, cached=2)
    with pytest.raises(ValueError, match="prefill history"):
        checked_trace(worker._step_records, [0, 1, 9], [3, 4], cached=2)
    path = tmp_path / "consumer.safetensors"
    worker.finish_qwen4_steps(str(path), PROMPT, [3, 4], None, 2)
    report = json.loads(path.with_suffix(".json").read_text())
    assert report["cached"] == 2 and report["steps"][0]["positions"] == [2]
    assert load_file(path)["input_ids"].tolist() == PROMPT + [3]


def test_prefix_comparison_includes_flip_but_not_different_contexts():
    worker = replay()
    _, baseline = checked_trace(worker._step_records, PROMPT, OUTPUT, METRICS)
    worker.finish_qwen4_steps()
    other = {name: tensor.clone() for name, tensor in baseline.items()}
    other["tokens"][2] = other["input_ids"][len(PROMPT) + 2] = 9
    other["logits"][2, 9] = 5
    with pytest.raises(ValueError, match="Different input_ids"):
        compare(baseline, other)
    baseline["layer.0.mlp"] = torch.zeros(5, 7)
    result = compare_shared_prefix(baseline, other)
    assert result["shared_prefix"] == {
        "reference_steps": 5,
        "actual_steps": 5,
        "compared_steps": 3,
        "first_different_token_index": 2,
    }
    assert len(result["steps"]) == 3
    assert result["steps"][-1]["actual_margin"] == 1
    assert result["steps"][-1]["reference_margin"] == 4
    other["input_ids"][-1] = 9
    with pytest.raises(ValueError, match="free-running"):
        compare_shared_prefix(baseline, other)


def test_prefix_comparison_checks_prompt_and_reports_different_lengths():
    worker = replay()
    _, baseline = checked_trace(worker._step_records, PROMPT, OUTPUT, METRICS)
    _, short = checked_trace(worker._step_records, PROMPT, OUTPUT[:2])
    worker.finish_qwen4_steps()
    scope = compare_shared_prefix(baseline, short)["shared_prefix"]
    assert scope["compared_steps"] == 2 and scope["first_different_token_index"] is None
    short["input_ids"][0] = 9
    with pytest.raises(ValueError, match="Different prompts"):
        compare_shared_prefix(baseline, short)


@pytest.mark.parametrize(
    "field,reason",
    [
        ("positions", "stale position"),
        ("after", "post-update state"),
        ("ids", "decode history"),
        ("logits", "non-finite"),
        ("draft", "greedy target"),
        ("metrics", "scheduler reported"),
        ("tokens", "visible completion"),
        ("sampled", "greedy target"),
        ("indices", "target row indices"),
    ],
)
def test_inconsistent_records_fail_and_remove_hooks(tmp_path, field, reason):
    worker = replay()
    tokens, metrics = OUTPUT.copy(), METRICS.copy()
    event, logits = worker._step_records[2]
    if field == "logits":
        logits[1, 0] = float("nan")
    elif field == "after":
        event[field]["resume"] = 2
    elif field == "draft":
        event["ids"][1] = event["sampled"][0]
    elif field == "metrics":
        metrics["accepted_tokens"] = 1
    elif field == "tokens":
        tokens[2] = 0
    else:
        event[field][0] += 1
    path = tmp_path / "invalid.safetensors"
    with pytest.raises(ValueError, match=reason):
        worker.finish_qwen4_steps(str(path), PROMPT, tokens, metrics)
    assert not list(tmp_path.iterdir())
    assert "sample" not in vars(worker.model_runner)


def test_restores_instance_override_after_sampler_exception():
    worker = Worker()
    runner = worker.model_runner

    def fail(*args, **kwargs):
        raise RuntimeError("sample failed")

    runner.sample = fail
    worker.start_qwen4_steps()
    with pytest.raises(RuntimeError, match="already active"):
        worker.start_qwen4_steps()
    with pytest.raises(RuntimeError, match="sample failed"):
        step(runner, PROMPT, [3])
    worker.finish_qwen4_steps()
    assert runner.sample is fail and not runner.model.logits_processor._forward_hooks
    worker.rank = 1
    worker.start_qwen4_steps()
    assert runner.sample is fail


class PairProcessor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection_hook = object()
        self.calls = []

    def forward(self, hidden):
        self.calls.append((self.projection_hook is not None, hidden.data_ptr()))
        if self.projection_hook is None:
            # The reference disagrees after prefill but cannot feed the sampler.
            scores = hidden.half()
            scores[:, 7] = scores[:, 3] * 2
            return scores
        return hidden.clone()


def paired_worker(rank):
    worker = Worker()
    worker.rank = rank
    processor = worker.model_runner.model.logits_processor = PairProcessor()
    worker._int8_projection = processor.projection_hook
    worker.start_qwen4_steps(pair_head=True)
    return worker, processor


@pytest.mark.parametrize("rank", [0, 3])
def test_pair_forces_int8_history_and_clips_uncommitted_rows(tmp_path, rank):
    worker, processor = paired_worker(rank)
    runner = worker.model_runner
    for ids, predicted in [(PROMPT[:2], 9), (PROMPT[2:], 3), ([3], 4), ([4], 5)]:
        step(runner, ids, [predicted])
        active, replay, outside = processor.calls[-3:]
        assert active[0] and not replay[0] and active[1] == replay[1]
        assert outside[0] and not processor._forward_hooks
        assert processor.projection_hook is worker._int8_projection
    assert len(processor.calls) == 12
    assert runner.req_states.all_token_ids.gpu[0, :6].tolist() == PROMPT + [3, 4, 5]
    path = tmp_path / "paired.safetensors"
    worker.finish_qwen4_steps(str(path), PROMPT, [3, 4])
    assert worker._reference_rows is None and "sample" not in vars(runner)
    if rank:
        assert not list(tmp_path.iterdir())
        return
    ref, actual = load_file(path.with_suffix(".fp16.safetensors")), load_file(path)
    assert ref["input_ids"].tolist() == actual["input_ids"].tolist() == PROMPT + [3]
    assert ref["tokens"].tolist() == [7, 4] and actual["tokens"].tolist() == [3, 4]
    assert len(compare(ref, actual)["steps"]) == 2
    assert json.loads(path.with_suffix(".json").read_text())["paired_top1_agree"] == 1


def test_reference_forward_failure_restores_projection():
    worker, processor = paired_worker(0)
    forward = processor.forward

    def fail_reference(hidden):
        if processor.projection_hook is None:
            raise RuntimeError("reference failed")
        return forward(hidden)

    processor.forward = fail_reference
    with pytest.raises(RuntimeError, match="reference failed"):
        step(worker.model_runner, PROMPT, [3])
    worker.finish_qwen4_steps()
    assert processor.projection_hook is worker._int8_projection
    assert not processor._forward_hooks and "sample" not in vars(worker.model_runner)


@pytest.mark.parametrize("malformed", ["missing", "duplicate", "nonfinite", "wrong-width"])
def test_malformed_paired_reference_not_saved(tmp_path, malformed):
    worker, _ = paired_worker(0)
    step(worker.model_runner, PROMPT, [3])
    rows = worker._reference_rows
    if malformed == "missing":
        rows.clear()
    elif malformed == "duplicate":
        rows.append(rows[0])
    elif malformed == "nonfinite":
        rows[0][0, 0] = float("nan")
    else:
        rows[0] = rows[0][:, :-1]
    with pytest.raises(ValueError, match="FP16"):
        worker.finish_qwen4_steps(str(tmp_path / "bad.safetensors"), PROMPT, [3])
    assert not list(tmp_path.iterdir())
