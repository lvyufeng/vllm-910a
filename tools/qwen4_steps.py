"""Single-request rank-zero observer for eager AR and greedy k=1 verification.

Observe only the target runner's sample window, not the draft LM head. A
rejected draft's second row is diagnostic, never part of the emitted sequence.
This intentionally synchronizes the device and must not be used for timing.
"""

import json
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch


def _state(runner, idx):
    state = runner.req_states
    return {
        "computed": int(state.num_computed_tokens.gpu[idx]),
        "total": int(state.total_len.gpu[idx]),
        "resume": int(runner.model_state.num_accepted_tokens_gpu[idx]),
    }


def _observe_sample(runner, batch, fn, args, kwargs):
    if batch.num_reqs != 1 or batch.num_draft_tokens not in (0, 1):
        raise ValueError("Step tracing requires a single request and at most one draft")
    idx = int(batch.idx_mapping[0])
    if idx < 0:
        raise ValueError("Cannot trace a masked request")
    size = int(batch.num_tokens)
    event = {
        "slot": idx,
        "ids": batch.input_ids[:size].tolist(),
        "positions": batch.positions[:size].tolist(),
        "indices": batch.logits_indices.tolist(),
        "drafts": int(batch.num_draft_tokens),
        "before": _state(runner, idx),
    }
    captured = []

    def logits_hook(_module, _args, logits):
        captured.append(logits.detach().to(device="cpu", dtype=torch.float32, copy=True))

    # Prefill and a no-draft tail go through the normal sampler. Both samplers
    # return the worker's real counts, before the scheduler's output length trim.
    with runner.get_model().logits_processor.register_forward_hook(logits_hook):
        result = fn(*args, **kwargs)
    if len(captured) != 1:
        raise ValueError(f"Expected one target logits projection, got {len(captured)}")
    output, sampled, rejected = result
    count = int(sampled[0])
    if not 0 <= count <= output.sampled_token_ids.shape[1]:
        raise ValueError(f"Invalid sampled count {count}")
    event.update(sampled=output.sampled_token_ids[0, :count].tolist(), rejected=int(rejected[0]))
    return result, (event, captured[0])


def checked_trace(records, prompt, tokens, metrics=None, cached=0):
    """Reconstruct committed score rows from actual query spans and sampler counts."""
    prompt, tokens = list(prompt), list(tokens)
    if not prompt or not tokens:
        raise ValueError("Empty prompt or generation")
    if cached not in (0, len(prompt) - 1) or (cached and metrics is not None):
        raise ValueError("Step tracing only supports a fresh prompt or a non-speculative N-1 hit")
    events, scores, consumed, generated = [], [], prompt[:cached], []
    resume = 1
    verified = accepted = 0
    for i, (event, logits) in enumerate(records):
        if len(generated) >= len(tokens):
            # Asynchronous scheduling may run ahead of the length stop. Do not
            # report such trailing worker calls as scheduler-verified drafts.
            break
        ids, drafted = event["ids"], event["drafts"]
        sampled, rejected = event["sampled"], event["rejected"]
        start = len(consumed)
        end = start + len(ids)
        before = {"computed": start, "total": len(prompt) + len(generated), "resume": resume}
        if event["before"] != before or event["positions"] != list(range(start, end)):
            raise ValueError(f"Step {i}: stale position, history length or resume count: {event}")
        if not ids or drafted not in (0, 1) or rejected not in (0, 1) or rejected > drafted:
            raise ValueError(f"Step {i}: invalid query or rejection count: {event}")
        if start < len(prompt):
            if drafted or ids != prompt[start:end]:
                raise ValueError(f"Step {i}: unexpected prefill history: {event}")
        elif len(ids) != 1 + drafted or not generated or ids[0] != generated[-1]:
            raise ValueError(f"Step {i}: unexpected decode history: {event}")
        partial = end < len(prompt)
        rows = len(event["indices"])
        if (rows != 1 + drafted and not (partial and rows == 0)) or event["indices"] != list(
            range(len(ids) - rows, len(ids))
        ):
            raise ValueError(f"Step {i}: unexpected target row indices: {event}")
        if logits.ndim != 2 or len(logits) != rows or not torch.isfinite(logits).all():
            raise ValueError(f"Step {i}: non-finite or incorrectly shaped target logits")
        top = logits.argmax(-1).tolist()
        expected = [] if partial else top[: rows - rejected]
        if (drafted and rejected != int(ids[1] != top[0])) or sampled != expected:
            raise ValueError(f"Step {i}: verifier disagrees with greedy target {top}: {event}")
        verified += drafted
        accepted += drafted - rejected
        consumed.extend(ids[: len(ids) - rejected])
        visible = min(len(sampled), len(tokens) - len(generated))
        generated.extend(sampled)
        resume = max(1, len(sampled))
        after = {"computed": len(consumed), "total": len(prompt) + len(generated), "resume": resume}
        if event.get("after") != after:
            raise ValueError(f"Step {i}: post-update state mismatch; expected {after}, got {event}")
        decision = ("reject" if rejected else "accept") if drafted else ("chunk" if partial else "target")
        best = logits.topk(min(5, logits.shape[1]), dim=-1)
        events.append(
            dict(
                event,
                decision=decision,
                visible=visible,
                top_ids=best.indices.tolist(),
                top_logits=best.values.tolist(),
            )
        )
        if visible:
            scores.append(logits[:visible])
    if generated[: len(tokens)] != tokens or consumed != prompt + generated[:-1]:
        raise ValueError("Worker token history disagrees with the visible completion")
    if metrics is not None and (verified, accepted) != (metrics["verified_tokens"], metrics["accepted_tokens"]):
        raise ValueError(f"Observed {accepted}/{verified} accepted drafts; scheduler reported {metrics}")
    report = {
        "steps": events,
        "extra_worker_steps": len(records) - len(events),
        "metrics": metrics,
        "cached": cached,
    }
    tensors = {
        "input_ids": torch.tensor(consumed[: len(prompt) + len(tokens) - 1], device="cpu"),
        "prompt_length": torch.tensor(len(prompt), device="cpu"),
        "tokens": torch.tensor(tokens, device="cpu"),
        "logits": torch.cat(scores),
    }
    return report, tensors


def _reference_hook(projection, rows):
    """Replay on all TP ranks, keeping gathered FP16 scores only on rank zero."""

    def pair(module, args, kwargs, logits):
        if module.projection_hook is not projection:
            raise RuntimeError("INT8 projection changed during paired trace")
        module.projection_hook = None
        try:
            # Direct forward bypasses this hook and the sampler's observer.
            # Only the original INT8 result goes back to the sampler.
            reference = module.forward(*args, **kwargs)
        finally:
            module.projection_hook = projection
        if rows is not None:
            if reference is None or reference.ndim != 2 or reference.shape != logits.shape:
                raise ValueError("FP16 and INT8 projection shapes disagree")
            rows.append(reference.detach().to(device="cpu", dtype=torch.float32, copy=True))

    return pair


def _paired_trace(rows, report, actual):
    """FP16 predictions forced onto INT8 history for the comparator's exact mode."""
    events = report["steps"]
    if len(rows) != len(events) + report["extra_worker_steps"]:
        raise ValueError("Missing or duplicate FP16 projections")
    visible = []
    for i, event in enumerate(events):
        if len(rows[i]) != len(event["indices"]) or event["drafts"]:
            raise ValueError(f"Unexpected paired AR rows at step {i}")
        if event["visible"]:
            visible.append(rows[i][: event["visible"]])
    logits = torch.cat(visible)
    if logits.shape != actual["logits"].shape or not torch.isfinite(logits).all():
        raise ValueError("Invalid FP16 reference logits")
    return {**actual, "tokens": logits.argmax(-1), "logits": logits}


def _attach_cube(stack, model, library):
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    if __package__:
        from .qwen4_drift import _install_cube
    else:
        from qwen4_drift import _install_cube

    layers = model.model.layers
    if len(layers) != 40 or model.model.use_hc_sequence_parallel or any(b.use_sequence_parallel for b in layers):
        raise ValueError("Cube steps require 40 unsharded target layers")
    return _install_cube(stack, layers, AscendUnquantizedLinearMethod, library, cube_layers=40, cube_ba=True)


def _cube_stats(controls, records, rank):
    """Count all target calls, including asynchronous steps after the length stop."""
    import hashlib

    if __package__:
        from .qwen4_drift import _cube_sites
    else:
        from qwen4_drift import _cube_sites

    if set(controls) != _cube_sites(40, True):
        raise ValueError("Incomplete Cube target sites")
    spans = list(controls["0.qkv"].sizes)
    if not spans or (rank == 0 and spans != [len(event["ids"]) for event, _ in records]):
        raise ValueError("Cube target spans disagree with the sampler")
    weights = {name: control.verify_calls(spans) for name, control in controls.items()}
    replicated = {k: v for k, v in weights.items() if k.endswith((".attn", ".mlp"))}

    def fingerprint(items):
        return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()

    return dict(sites=len(controls), spans=spans, weights=fingerprint(weights), hc=fingerprint(replicated))


class StepWorker:
    """Observers last one generate(); optional INT8 overrides last the engine."""

    def enable_int8_projection(self, library, tp):
        from int8_head_910a import install_projection

        self._int8_projection = install_projection(self.model_runner.get_model(), library, tp)
        return self.rank, self._int8_projection.op.vocab

    def int8_projection_counts(self):
        return self.rank, self._int8_projection.rows

    def enable_int8_experts(self, library, pair, verify_ri=False):
        from int8_experts_910a import install_experts

        if verify_ri and getattr(self, "_ri_moe", None) is not None:
            raise RuntimeError("RI expert replay is already enabled")
        replay_type = None
        if verify_ri:
            from probe_graph_910a import VerifiedExpertReplay

            replay_type = VerifiedExpertReplay
        self._int8_experts = install_experts(self.model_runner.get_model(), library, pair)
        if replay_type is not None:
            call = self._int8_experts[0]
            original = call.op
            replay = replay_type(original)
            call.op = replay
            self._ri_moe = {
                "call": call,
                "original": original,
                "replay": replay,
                "released": False,
                "evidence": None,
            }
        return self.rank, len(self._int8_experts)

    def int8_expert_counts(self):
        calls = self._int8_experts
        stats = {"rows": [c.rows for c in calls]}
        if calls[0].reference is not None:
            worst = min(range(len(calls)), key=lambda i: calls[i].min_cosine)
            stats.update(layer=worst, min_cosine=calls[worst].min_cosine, max_abs=max(c.max_abs for c in calls))
        ri = getattr(self, "_ri_moe", None)
        if ri is not None:
            stats["ri"] = ri["replay"].stats()
        return self.rank, stats

    def _release_ri_moe(self, source):
        state = getattr(self, "_ri_moe", None)
        if state is None:
            return None
        if state["released"]:
            evidence = dict(state["evidence"] or {})
            evidence.update(already=True, source=source)
            return evidence
        call, original, replay = state["call"], state["original"], state["replay"]
        if call.op is not replay and not (state.get("restoring") and call.op is original):
            raise RuntimeError("RI expert replay lost ownership of layer 0 op; refusing to restore")
        call.op = original
        state["restoring"] = True
        replay.close()
        state["released"] = True
        evidence = {
            "rank": self.rank,
            "layer": 0,
            "source": source,
            "restored": call.op is original,
            "closed": True,
            "already": False,
        }
        state["evidence"] = evidence
        print(
            f"RI_MOE_CLOSE source={source} rank={self.rank} layer=0 "
            f"restored={evidence['restored']} closed=True already=False",
            flush=True,
        )
        return evidence

    def release_ri_moe(self):
        evidence = self._release_ri_moe("rpc")
        return self.rank, evidence if evidence is not None else {"enabled": False}

    def destroy_worker_extension(self):
        if getattr(self, "_step_hooks", None) is not None:
            self.finish_qwen4_steps()
        self._gdn_requests = []
        state = getattr(self, "_ri_moe", None)
        if state is not None and not state["released"]:
            self._release_ri_moe("shutdown")

    def start_qwen4_steps(self, pair_head=False, verify_gdn=False, cube=None):
        if pair_head and verify_gdn:
            raise ValueError("GDN replay requires FP16-only step tracing")
        if getattr(self, "_step_hooks", None) is not None:
            raise RuntimeError("Step observer already active")
        if cube is not None and (pair_head or verify_gdn or not cube):
            raise ValueError("Cube steps require an isolated FP16 trace")
        if self.rank != 0 and not (pair_head or verify_gdn or cube):
            return
        runner = self.model_runner
        original, post = runner.sample, runner.postprocess_sampled
        records = self._step_records = []
        self._reference_rows = [] if pair_head and self.rank == 0 else None
        if pair_head:
            processor = runner.get_model().logits_processor
            pair = _reference_hook(self._int8_projection, self._reference_rows)

        def sample(*args, **kwargs):
            with processor.register_forward_hook(pair, with_kwargs=True) if pair_head else nullcontext():
                if self.rank != 0:
                    return original(*args, **kwargs)
                batch = args[1] if len(args) > 1 else kwargs["input_batch"]
                result, record = _observe_sample(runner, batch, original, args, kwargs)
                records.append(record)
                return result

        def update(*args, **kwargs):
            result = post(*args, **kwargs)
            event, _ = records[-1]
            event["after"] = _state(runner, event["slot"])
            return result

        with ExitStack() as stack:
            controls = _attach_cube(stack, runner.get_model(), cube) if cube else None
            self._gdn_samples = None
            if verify_gdn:
                if __package__:
                    from .qwen4_gdn_replay import attach_target
                else:
                    from qwen4_gdn_replay import attach_target

                self._gdn_samples = attach_target(stack, runner.get_model().model.layers[0].linear_attn)
            overrides = {"sample": sample} if self.rank == 0 or pair_head else {}
            if self.rank == 0:
                overrides["postprocess_sampled"] = update
            for name, fn in overrides.items():
                if name in vars(runner):
                    stack.callback(setattr, runner, name, vars(runner)[name])
                else:
                    stack.callback(delattr, runner, name)
                setattr(runner, name, fn)
            self._step_cube = controls
            self._step_hooks = stack.pop_all()

    def finish_qwen4_steps(self, destination=None, prompt=None, tokens=None, metrics=None, cached=0):
        if getattr(self, "_step_hooks", None) is None:
            return
        self._step_hooks.close()
        self._step_hooks = None
        records, self._step_records = self._step_records, []
        rows, self._reference_rows = self._reference_rows, None
        samples, self._gdn_samples = self._gdn_samples, None
        controls, self._step_cube = self._step_cube, None
        cube = None
        if controls is not None and destination is not None:
            cube = self.rank, _cube_stats(controls, records, self.rank)
        if samples is not None:
            if destination is None:
                self._gdn_requests = []
                return
            if not samples:
                raise ValueError("GDN observer did not see the target layer")
            self._gdn_requests = [*getattr(self, "_gdn_requests", []), samples]
        if destination is None or self.rank != 0:
            return cube
        from safetensors.torch import save

        report, tensors = checked_trace(records, prompt, tokens, metrics, cached)
        path = Path(destination)
        if cube is not None:
            report["cube_steps"] = cube[1]
        if rows is not None:
            reference = _paired_trace(rows, report, tensors)
            report["paired_top1_agree"] = int((reference["tokens"] == tensors["tokens"]).sum())
            with path.with_suffix(".fp16.safetensors").open("xb") as f:
                f.write(save(reference))
        with path.with_suffix(".json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        with path.open("xb") as f:
            f.write(save(tensors))
        if samples is not None:
            if __package__:
                from .qwen4_gdn_replay import schedule
            else:
                from qwen4_gdn_replay import schedule

            return schedule(report)
        return cube

    def verify_gdn_replays(self, plans):
        if getattr(self, "_step_hooks", None) is not None:
            raise RuntimeError("Do not build a graph during generation")
        requests, self._gdn_requests = getattr(self, "_gdn_requests", []), []
        if __package__:
            from .qwen4_gdn_replay import replay_requests
        else:
            from qwen4_gdn_replay import replay_requests
        from vllm_ascend.attention import gdn_910a

        layer = self.model_runner.get_model().model.layers[0].linear_attn
        torch.npu.synchronize()
        return self.rank, replay_requests(gdn_910a, layer, requests, plans, torch.npu.current_stream())
