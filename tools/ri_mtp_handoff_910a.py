# SPDX-License-Identifier: Apache-2.0
"""Read-only, single-request TP8 k=1 handoff control for the pinned v2 runner.

The two private replays are NOT connected by a synthetic activation. The
original final target mixer, sampler, state update and drafter own every byte
passed between the models. Only shape/decision evidence leaves this worker.
"""

from contextlib import ExitStack
from copy import deepcopy
from functools import partial

import torch

if __package__:
    from . import qwen4_steps as steps, ri_draft_910a as draft, ri_segment_910a as segment
    from .ri_int8_prompt_910a import worker_vote
else:
    import qwen4_steps as steps
    import ri_draft_910a as draft
    import ri_segment_910a as segment
    from ri_int8_prompt_910a import worker_vote


_READER = "ri_int8_mtp_routes"
_PAIR, _SUFFIX = "native_pair_int8", "draft_int8"
_MAX_STEPS = 32  # Bound CPU score snapshots, including asynchronous run-ahead.


def _require(ok, message):
    if not ok:
        raise RuntimeError(f"MTP handoff: {message}")


def _schedule(rows, prompt, output, metrics):
    """Reconstruct the committed prefix separately from physical worker work."""
    _require(
        type(prompt) is int and 3 <= prompt <= 16 and type(output) is int and 2 <= output <= 16,
        "invalid request lengths",
    )
    _require(isinstance(rows, list) and 2 <= len(rows) <= _MAX_STEPS, "missing or excessive steps")
    generated = verified = rejected = extra = second = heads = total = 0
    previous = 0
    for i, row in enumerate(rows):
        _require(isinstance(row, list) and len(row) == 3 and all(type(x) is int for x in row), "invalid step")
        n, reject, propose = row
        _require((n == prompt if not i else n in (1, 2)) and propose in (0, 1), "invalid query or proposal")
        drafted = int(n == 2)
        _require(0 <= reject <= drafted <= previous, "verification without matching proposal")
        if generated < output:
            generated += 1 + drafted - reject
            verified += drafted
            rejected += reject
        else:
            extra += 1
        total += n
        heads += propose
        previous = propose
        second += int(drafted and not reject and i + 1 < len(rows))
    _require(
        generated >= output
        and verified
        and metrics
        == dict(
            draft_tokens=verified,
            verified_tokens=verified,
            accepted_tokens=verified - rejected,
            rejected_tokens=rejected,
        ),
        "scheduler or visible length disagrees with worker",
    )
    return dict(
        steps=len(rows),
        feedback_rows=total,
        draft_heads=heads,
        second_column=second,
        extra_worker_steps=extra,
        trimmed_tokens=generated - output,
    )


def validate(reports, previous, prompt, output, metrics):
    """Bind both cumulative graph reports and vocabulary counts to this request."""
    if previous is not None:
        _require(previous.keys() == reports.keys(), "missing prior rank")
    for rank, report in reports.items():
        current, reader = report["mtp_handoff"], report[_READER]
        prior = previous[rank] if previous else {}
        before, counts = prior.get("mtp_handoff", {}), prior.get(_READER, {})
        _require(
            isinstance(current, dict) and set(current) == {_PAIR, _SUFFIX, "request", "schedule", "coverage"},
            "incomplete report",
        )
        rows = current["schedule"]
        coverage = _schedule(rows, prompt, output, metrics)
        _require(
            rows == reports[0]["mtp_handoff"]["schedule"]
            and current["coverage"] == coverage
            and type(current["request"]) is int
            and current["request"] == before.get("request", 0) + 1,
            "inconsistent request or rank schedule",
        )
        n = coverage["steps"]
        decoded = coverage["feedback_rows"] - prompt
        for branch in (_PAIR, _SUFFIX):
            stats, last = current[branch], before.get(branch, {})
            _require(
                stats["calls"] - last.get("calls", 0) == n - 1
                and stats["rows"] - last.get("rows", 0) == decoded
                and stats["prefills"] == current["request"],
                "graph coverage disagrees with physical steps",
            )
        _require(
            current[_PAIR]["second_column"] - before.get(_PAIR, {}).get("second_column", 0)
            == coverage["second_column"],
            "wrong GDN resume column",
        )
        for key, added in dict(
            head_calls=n,
            head_rows=1 + decoded,
            draft_head_calls=coverage["draft_heads"],
            draft_head_rows=coverage["draft_heads"],
        ).items():
            _require(
                type(reader.get(key)) is int and reader[key] - counts.get(key, 0) == added,
                f"wrong {key} on rank {rank}",
            )


def _same(actual, saved, label):
    _require(segment._bitwise_equal(actual, saved), f"changed {label}")


def _bind(stack, owner, name, callback, *, installed=False):
    if name in vars(owner):
        _require(installed, f"existing {name} override")
        stack.callback(setattr, owner, name, vars(owner)[name])
    else:
        stack.callback(delattr, owner, name)
    setattr(owner, name, partial(callback, getattr(owner, name)))


class _Handoff:
    def __init__(self, runner, target, suffix, vote):
        self.runner, self.target, self.suffix, self.vote = runner, target, suffix, vote
        self.model, self.spec = runner.get_model(), runner.speculator
        self.request = 1
        self.reset()

    def reset(self):
        self.phase = "target"
        self.records, self.schedule = [], []
        self.proposal = self.feedback = self.sample_rows = self.batch = None
        self.column = self.target.second_column
        self.base = self.target.calls, self.target.rows, self.suffix.calls, self.suffix.rows
        self.rows = 0

    def _progress(self, op, base):
        calls, rows = base
        _require(
            op.pending is None
            and op.prefills == self.request
            and op.calls == calls + len(self.schedule)
            and op.rows == rows + self.rows,
            "missing or duplicate graph boundary",
        )

    def _check(self, phase, fn):
        # Every participant must vote even if only one rank rejected its local
        # snapshot. Do not wrap upstream model execution in this rendezvous.
        try:
            _require(self.phase == phase, f"expected {phase}, got {self.phase}")
            tag = fn()
        except Exception as exc:
            self.phase = "failed"
            self.vote(None)
            raise RuntimeError(f"MTP handoff {phase}: {exc}") from exc
        if not self.vote((self.request, len(self.schedule), phase, tag)):
            self.phase = "failed"
            raise RuntimeError(f"MTP handoff {phase}: inconsistent TP step")

    def enter(self, original, **kwargs):
        def check():
            n = len(kwargs["hidden_states"])
            _require(
                len(self.schedule) < _MAX_STEPS and (3 <= n <= 16 if not self.schedule else n in (1, 2)),
                "unexpected target query",
            )
            self.n = n
            return n, n in self.target.graphs

        self._check("target", check)
        if self.schedule:
            self.rows += self.n
        self.phase = "mixer"
        return original(**kwargs)

    def mixer(self, original, *args, **kwargs):
        result = original(*args, **kwargs)

        def check():
            feedback, sample, extra = result
            self._progress(self.target, self.base[:2])
            _require(
                extra is None
                and feedback.shape == (self.n, 8192)
                and sample.shape == (self.n, 2048)
                and feedback.dtype == sample.dtype == torch.float16,
                "unexpected final HC layout",
            )
            ((self.feedback, self.sample_rows),) = segment._snapshot([(feedback, sample)])
            _require(torch.isfinite(self.feedback).all() and torch.isfinite(self.sample_rows).all(), "nonfinite HC")
            return self.n

        self._check("mixer", check)
        self.phase = "sample"
        return result

    def sample(self, original, hidden_states, input_batch, grammar_output):
        batch = input_batch

        def check():
            _require(
                grammar_output is None
                and batch.num_reqs == 1
                and batch.num_tokens == self.n
                and batch.num_tokens_after_padding == self.n
                and batch.num_draft_tokens == int(self.n == 2),
                "expected single unpadded greedy request",
            )
            _same(hidden_states, self.sample_rows, "target sampler input")
            _same(self.model.get_mtp_target_hidden_states()[: self.n], self.feedback, "target MTP buffer")
            if batch.num_draft_tokens:
                _require(self.proposal is not None and int(batch.input_ids[1]) == self.proposal, "stale proposal")
            offset = self.target.second_column - self.column
            _require(offset == (len(self.records[-1][0]["sampled"]) - 1 if self.records else 0), "stale GDN column")
            self.column = self.target.second_column
            return self.n, offset

        self._check("sample", check)
        self.phase = "target logits"

        def projection(module, args):
            def check_input():
                _same(args[1], self.sample_rows[batch.logits_indices.cpu().long()], "selected target logits rows")
                return len(args[1])

            self._check("target logits", check_input)
            self.phase = "sampling"

        with self.model.logits_processor.register_forward_pre_hook(projection):
            result, record = steps._observe_sample(
                self.runner, batch, original, (hidden_states, batch, grammar_output), {}
            )
        self.records.append(record)
        self.batch = batch
        self.phase = "propose"
        return result

    def propose(self, original, *args, **kwargs):
        event = self.records[-1][0]

        def check():
            batch, _, _, hidden, aux, sampled, rejected = args[:7]
            self.want = kwargs["num_speculative_tokens"]
            _require(
                batch is self.batch
                and not aux
                and self.want in (0, 1)
                and int(sampled[0]) == len(event["sampled"])
                and int(rejected[0]) == event["rejected"],
                "wrong sampler handoff",
            )
            _same(hidden, self.feedback, "target feedback")
            event["after"] = steps._state(self.runner, event["slot"])
            self.top = None
            return self.n, self.want, event["rejected"], self.n in self.suffix.graphs

        self._check("propose", check)
        self.phase = "predictor"
        with self.spec.model.logits_processor.register_forward_hook(self.draft_logits):
            result = original(*args, **kwargs)

        def done():
            _require(
                result.shape == (1, 1) and int(result[0, 0]) == (self.top if self.want else -1),
                "proposal differs from greedy draft",
            )
            self.proposal = self.top
            _same(self.model.get_mtp_target_hidden_states()[: self.n], self.feedback, "feedback after draft")
            return self.proposal

        self._check("returned", done)
        self.schedule.append([self.n, event["rejected"], int(self.want)])
        self.feedback = self.batch = self.sample_rows = None
        self.phase = "target"
        return result

    def predictor(self, original, **kwargs):
        def check():
            event = self.records[-1][0]
            n = self.n - event["rejected"]
            # A rejected position still executes QSA/HC but its token and
            # position are stale by design. Only compare the live prefix.
            _require(
                0 < n <= self.n
                and int(self.spec.last_token_indices[0]) == n - 1
                and kwargs["input_ids"][:n].tolist() == event["ids"][1:n] + [event["sampled"][-1]]
                and kwargs["positions"][:n].tolist() == event["positions"][:n],
                "wrong shifted draft inputs",
            )
            _same(kwargs["hidden_states"], self.feedback, "predictor HC input")
            self.selected = n - 1
            return n, self.suffix.calls, self.suffix.prefills

        self._check("predictor", check)
        self.phase = "suffix"
        result = original(**kwargs)

        def check_output():
            sample, multi = result
            _same(sample, self.sample_rows, "draft mixer sample")
            _same(multi, self.multi, "draft mixer feedback")
            self.multi = None
            self.sample_rows = self.sample_rows[self.selected : self.selected + 1]
            return self.selected

        self._check("outputs", check_output)
        self.phase = "draft logits" if self.want else "returned"
        return result

    def draft_mixer(self, original, *args, **kwargs):
        result = original(*args, **kwargs)

        def check():
            self._progress(self.suffix, self.base[2:])
            ((self.multi, self.sample_rows),) = segment._snapshot([result[:2]])
            _require(
                self.multi.shape == (self.n, 8192) and self.sample_rows.shape == (self.n, 2048),
                "wrong predictor outputs",
            )
            return self.n

        self._check("suffix", check)
        self.phase = "outputs"
        return result

    def draft_logits(self, module, args, logits):
        def check():
            _same(args[1], self.sample_rows, "selected draft logits row")
            scores = logits.detach().cpu()
            _require(scores.ndim == 2 and len(scores) == 1 and torch.isfinite(scores).all(), "invalid draft scores")
            self.top = int(scores.argmax(-1)[0])
            return self.top

        self._check("draft logits", check)
        self.phase = "returned"

    def finish(self, prompt, tokens, metrics):
        _require(self.phase == "target" and len(self.records) == len(self.schedule), "unfinished step")
        coverage = _schedule(self.schedule, len(prompt), len(tokens), metrics)
        # Check *all* state transitions, even speculative work the scheduler
        # discarded. Never publish raw scores, prompts, proposals or token IDs.
        generated = [t for event, _ in self.records for t in event["sampled"]]
        _require(generated[: len(tokens)] == list(tokens), "output tokens disagree")
        trace, _ = steps.checked_trace(self.records, prompt, generated)
        _require(not trace["extra_worker_steps"], "unchecked worker steps")
        report = {
            "request": self.request,
            "schedule": self.schedule,
            "coverage": coverage,
            _PAIR: deepcopy(self.target.stats()),
            _SUFFIX: deepcopy(self.suffix.stats()),
        }
        self.request += 1
        self.reset()
        return report


def install(stack, runner, readers, libraries):
    """Two independent private HCCL domains; one TP host rendezvous order."""
    from ri_int8_910a import attach_mtp
    from vllm.distributed import get_tp_group

    vote = worker_vote()
    tp = get_tp_group()
    with ExitStack() as inner:

        def local(stage, fn):
            try:
                result = fn()
            except Exception:
                vote(None)
                raise
            _require(vote(stage), f"peer rejected {stage}")
            return result

        def pack():
            live = attach_mtp(inner, runner, *readers, True, device_routes=True)
            t, d = live.target, live.draft
            _require(
                t.head is d.head
                and t.processor is not d.processor
                and t.head_replay is not d.head_replay
                and t.graphs[4].routes is not d.graphs[0].routes
                and not t.graphs[4].routes.calls
                and not d.graphs[0].routes.calls
                and not t.head_replay.calls
                and not d.head_replay.calls,
                "expected separate unused readers",
            )
            return live

        # _domain broadcasts a unique ID on the very same CPU group used by
        # vote. Never let one rank enter that broadcast while a peer reports
        # a local packing, model validation or hook installation failure.
        live = local("readers", pack)
        target_domain = segment._domain(inner, tp)
        target = local(
            "pair",
            lambda: segment.attach(
                inner, runner, ordered=True, live_int8=live.target, fused_pair=libraries, domain=target_domain
            ),
        )
        draft_domain = segment._domain(inner, tp)
        suffix = local("suffix", lambda: draft.attach(inner, runner, live_int8=live.draft, domain=draft_domain))

        def hooks():
            handoff = _Handoff(runner, target, suffix, vote)
            _bind(inner, target.blocks[0], "forward", handoff.enter, installed=True)
            _bind(inner, handoff.model.model.hyper_connection_mixer, "combine_and_mix", handoff.mixer)
            _bind(inner, runner, "sample", handoff.sample)
            _bind(inner, handoff.spec, "propose", handoff.propose)
            _bind(inner, handoff.spec.model, "forward", handoff.predictor)
            _bind(inner, suffix.final, "combine_and_mix", handoff.draft_mixer, installed=True)
            return handoff

        handoff = local("hooks", hooks)
        stack.enter_context(inner.pop_all())
        return {_READER: live, "mtp_handoff": handoff}
