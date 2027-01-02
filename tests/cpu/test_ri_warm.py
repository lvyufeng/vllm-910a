# SPDX-License-Identifier: Apache-2.0
"""Qualified TP8 joined replay through worker RPCs; no device or model files."""

import json
import sys
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
import test_ri_attention_bridge as sim
from test_ri_attention_bridge import KEY, Lab, fast
from tools import probe
from tools.ri_warm_910a import Timing


BRIDGE = "ri_joined_bridge"
WARM = "ri_warm"
METRICS = dict(draft_tokens=1, verified_tokens=1, accepted_tokens=1, rejected_tokens=0)


class RepeatLab(Lab):
    timing = True

    def __init__(self, patch, stack, root, **kw):
        super().__init__(patch, stack, root, join=True, **kw)
        self.args.time_ri_joined = True
        self.args.check_fast = False
        self.args.repeat = 5
        self.args.max_tokens = 4 if self.mtp else 3
        self.args.interleave_ids = None
        self.cfg = fast.configuration(self.args)
        self.key = "ri_int8_mtp_routes" if self.mtp else "ri_int8_routes"
        self.metrics = METRICS if self.mtp else None
        self.calls = []

    def run(self):
        results = []
        for i, n in enumerate((3, 2, 1) if self.mtp else (3, 1, 1)):
            for draft in range(1 + self.mtp):
                out = self.step(n, 100 + 10 * i + draft, draft=bool(draft))
                results.append(torch.cat(out, dim=1).clone())
        return results

    def validate(self, replies, previous=None):
        return fast.validate_reports(
            replies,
            8,
            self.cfg,
            False,
            previous,
            prompt_rows=3,
            output_rows=self.args.max_tokens,
            metrics=self.metrics,
        )

    def reports(self):
        _, stats = self.worker.fast_stats_910a()
        return [(i, deepcopy(stats)) for i in range(8)]

    def collective_rpc(self, name, args=()):
        self.calls.append(name)
        if name == "install_fast_910a":
            assert args == (self.cfg, False)
            self.start()
        elif name == "fast_stats_910a":
            return self.reports()
        elif name == "arm_ri_reuse_910a":
            assert self.worker.arm_ri_reuse_910a(*args) == self.worker.rank
        else:
            assert name == "release_fast_910a"
            self.close()
        return list(range(8))


def assert_same(first, current):
    assert all(torch.equal(a, b) for a, b in zip(first, current, strict=True))


@pytest.mark.parametrize("mtp", [False, True])
def test_warm_rpcs_reuse_and_immutable_evidence(monkeypatch, tmp_path, mtp):
    with ExitStack() as stack, torch.inference_mode():
        lab = RepeatLab(monkeypatch, stack, tmp_path, mtp=mtp)
        lab.start()
        gate = lab.worker._fast_ops[WARM]
        first = lab.run()
        before = lab.reports()
        previous = lab.validate(before)
        assert not gate.active and lab.parent.verify and not gate.reusing
        with pytest.raises(RuntimeError, match="unfinished"):
            lab.worker.fast_stats_910a()
        checked = [reader.op.calls for reader in lab.target.graphs]
        assert checked == [3] * 40
        a, b = (82, 80) if mtp else (80, 78)
        upstream, private = lab.upstream_calls, lab.private_calls
        assert upstream == 3 * (80 + 2 * mtp)
        assert private == (a + b) * (3 if mtp else 2)
        for req in range(2, 6):
            assert lab.worker.arm_ri_reuse_910a(req) == 0
            assert gate.active and gate.reusing and not lab.parent.verify
            assert_same(first, lab.run())
            assert lab.upstream_calls == upstream + (req - 1) * (82 + 2 * mtp)
            assert lab.private_calls == private + (req - 1) * (a + b)
            assert checked == [reader.op.calls for reader in lab.target.graphs]
            replies = lab.reports()
            current = lab.validate(replies, previous)
            stats = current[0]
            assert stats[WARM]["expert_reuses"] == b * (req - 1)
            assert stats[WARM]["attention_reuses"] == a * (req - 1)
            assert stats[KEY]["handoffs"] == a * req
            assert stats[BRIDGE]["handoff_checks"] == b * req
            assert stats[BRIDGE]["verify_calls"] == b and stats[KEY]["verify_calls"] == a
            assert stats[lab.key]["route_checks"] == 120 * req
            assert stats[lab.key]["route_audits"] == stats[lab.key]["verify_calls"] == 120
            assert stats[lab.key]["head_checked"] == 3
            if mtp:
                assert stats[lab.key]["draft_head_checked"] == 3 and stats[lab.key]["draft_route_checks"] == 3 * req
            if req == 2:
                for path, field in (
                    (KEY, "native_checked"),
                    (BRIDGE, "graphs"),
                    (BRIDGE, "handoff_checks"),
                    (lab.key, "head_checked"),
                    (lab.key, "route_audits"),
                    (WARM, "preflights"),
                    (WARM, "attention_reuses"),
                    (WARM, "route_matches"),
                ):
                    corrupt = deepcopy(replies)
                    for _, one in corrupt:
                        one[path][field] += 1
                    with pytest.raises(RuntimeError):
                        lab.validate(corrupt, previous)
                corrupt = deepcopy(replies)
                for _, one in corrupt:
                    one[WARM]["schedule"][0][1] = 4
                with pytest.raises(RuntimeError):
                    lab.validate(corrupt, previous)
                # Changing a reply must not change the worker schedule.
                replies[0][1][WARM]["schedule"][0][1] = 4
                assert gate.schedule[0] == [0, 3]
                replies[0][1][WARM]["schedule"][0][1] = 3
            previous = current
        assert lab.rig.replays == 5 * b and lab.opened == (82 if mtp else 40)
        with pytest.raises(RuntimeError, match="arm"):
            lab.worker.arm_ri_reuse_910a(6)
        lab.close()
        assert gate.closed and not gate.routes and not gate.hooks
        assert all(h.warm is None for h in (*lab.target.hooks, lab.target.head_hook))
        with pytest.raises(RuntimeError, match="No qualified"):
            lab.worker.arm_ri_reuse_910a(2)


def test_only_explicit_bounded_joined_probe(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = RepeatLab(monkeypatch, stack, tmp_path)
        args = lab.args
        assert lab.cfg.keys() == {WARM, KEY, BRIDGE, lab.key}
        for k, v in (
            ("check_fast", True),
            ("ri_join_attention", False),
            ("ri_join_experts", False),
            ("ri_device_routes", False),
            ("repeat", 4),
            ("repeat", 33),
            ("max_tokens", 17),
            ("tp_size", 4),
            ("ri_qsa", True),
            ("ri_int8_prompt", True),
            ("ri_gdn", True),
            ("ri_fused_gdn_tail", args.ri_int8),
            ("interleave_ids", [9, 3, 4]),
            ("pd_role", "consumer"),
            ("ri_projection", True),
            ("trace", "not-used"),
            ("logprobs", 1),
        ):
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(args), **{k: v})))
        for extra, verify in (
            ({WARM: [3, 4, 4]}, False),
            ({WARM: [True, 2, 6]}, False),
            ({}, True),
            ({"ri_gdn": True}, False),
            ({KEY: "ri_fused_bridge"}, False),
            ({BRIDGE: ("ar", str(lab.rig.path))}, False),
        ):
            with pytest.raises(ValueError):
                lab.worker.install_fast_910a(dict(lab.cfg, **extra), verify)
        assert not lab.events
        lab.start()
        with pytest.raises(RuntimeError, match="arm"):
            lab.worker.arm_ri_reuse_910a(2)
        assert not lab.parent.warm.reusing and lab.check.closed
        lab.close()


def corrupt_route(patch, fault):
    original = sim._case

    def change(n, seed):
        x, weights, ids = original(n, seed)
        if seed == 111:
            if fault == "weight":
                weights.view(torch.int16)[0, 0] ^= 256
            else:
                ids[0, 0] = 256 if fault == "invalid" else int(ids[0, 0]) ^ 1
        return x, weights, ids

    patch.setattr(sim, "_case", change)


def tie_route(patch):
    # Two slots whose gate values tie may come back in the other order on a
    # later request: same experts, same weights per expert, swapped slots.
    original = sim._case

    def change(n, seed):
        x, weights, ids = original(n, seed)
        if seed == 111:
            ids, weights = ids.clone(), weights.clone()
            ids[0, 0], ids[0, 1] = ids[0, 1].clone(), ids[0, 0].clone()
            weights[0, 0], weights[0, 1] = weights[0, 1].clone(), weights[0, 0].clone()
        return x, weights, ids

    patch.setattr(sim, "_case", change)


def test_repeat_accepts_tied_route_order(monkeypatch, tmp_path):
    with ExitStack() as stack, torch.inference_mode():
        lab = RepeatLab(monkeypatch, stack, tmp_path, mtp=False)
        lab.start()
        lab.run()
        lab.validate(lab.reports())
        lab.worker.arm_ri_reuse_910a(2)
        lab.step(3, 100)
        tie_route(monkeypatch)
        lab.step(1, 110)
        assert not lab.check.closed and lab.parent.warm.reusing
        lab.close()


@pytest.mark.parametrize("fault", ["order", "route", "weight", "invalid", "deferred", "mutate", "reader", "graph"])
def test_repeat_rejects_changed_live_work_before_next_sum(monkeypatch, tmp_path, fault):
    with ExitStack() as stack, torch.inference_mode():
        lab = RepeatLab(monkeypatch, stack, tmp_path, mtp=False)
        lab.start()
        lab.run()
        lab.validate(lab.reports())
        if fault == "graph":
            lab.check.graphs[0, 1] = tuple(list(lab.check.graphs[0, 1]))
            with pytest.raises(RuntimeError, match="arm"):
                lab.worker.arm_ri_reuse_910a(2)
            lab.close()
            return
        lab.worker.arm_ri_reuse_910a(2)
        lab.step(3, 100)
        before = lab.upstream_calls, lab.private_calls
        if fault in ("route", "weight", "invalid"):
            corrupt_route(monkeypatch, fault)
        if fault == "reader":
            lab.target.graphs[1].graphs.pop(1)
        lab.fault = fault
        with pytest.raises(RuntimeError, match="Attention bridge"):
            lab.step(2 if fault == "order" else 1, 110)
        reached = 0 if fault == "order" else 1 if fault in ("mutate", "deferred") else 2
        assert lab.private_calls == before[1] + reached
        assert lab.upstream_calls == before[0] + int(reached == 2)
        assert lab.check.closed and lab.parent.warm.replays == 0
        with pytest.raises(RuntimeError):
            lab.worker.fast_stats_910a()
        lab.close()


@pytest.mark.parametrize("fault", ["attention", "expert", "ple", "head", "parameters"])
def test_matching_previous_outputs_cannot_hide_missing_work(monkeypatch, tmp_path, fault):
    with ExitStack() as stack, torch.inference_mode():
        lab = RepeatLab(monkeypatch, stack, tmp_path, mtp=False)
        lab.start()
        lab.run()
        lab.validate(lab.reports())
        lab.worker.arm_ri_reuse_910a(2)
        lab.step(3, 100)
        # Damage occurs after the arm barrier. Keep all static output buffers
        # and their prior values; only suppress the selected CPU submission.
        if fault in ("attention", "expert"):
            owner = lab.check if fault == "attention" else lab.parent
            region, _ = owner.graphs[0, 1]
            owner.graphs[0, 1] = region, lambda: None
        elif fault == "head":
            graph, _ = lab.target.head_replay.graphs[1]
            lab.target.head_replay.graphs[1] = graph, lambda: None
        elif fault == "parameters":
            lab.target.graphs[1].op.params[1][0][0] += 1
        else:
            lab.target.graphs[0].graphs[1].replay = lambda: None
        with pytest.raises(RuntimeError, match="missing or non-finite|changed INT8 kernel parameters"):
            lab.step(1, 110)
        assert lab.check.closed
        with pytest.raises(RuntimeError):
            lab.worker.fast_stats_910a()
        lab.close()


def test_timing_rejects_incomplete_or_uncomparable_series():
    def engine(accepted):
        return NS(collective_rpc=lambda name, args: list(range(accepted)))

    def reports(n):
        return {i: {WARM: {"request": n}} for i in range(8)}

    prompt = [1, 2, 3]
    tokens = [4, 5, 6, 7]
    for change in ("token", "decision", "prompt", "rank", "clock", "iteration"):
        timer = Timing(prompt, 4, 5, True)
        timer.accept(engine(8), reports(1), prompt, tokens, METRICS, 10.0)
        with pytest.raises(RuntimeError):
            timer.accept(
                engine(7 if change == "rank" else 8),
                reports(1 if change == "iteration" else 2),
                prompt[::-1] if change == "prompt" else prompt,
                tokens[::-1] if change == "token" else tokens,
                dict(METRICS, accepted_tokens=0, rejected_tokens=1) if change == "decision" else METRICS,
                float("nan") if change == "clock" else 1.0,
            )
        with pytest.raises(RuntimeError, match="incomplete"):
            timer.summary()


@pytest.mark.parametrize("release_failure", [True, False])
def test_probe_series_published_only_after_cleanup(monkeypatch, tmp_path, capsys, release_failure):
    with ExitStack() as stack, torch.inference_mode():
        lab = RepeatLab(monkeypatch, stack, tmp_path, mtp=False)
        (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
        monkeypatch.setenv("VLLM_ASCEND_910A", "1")
        args = [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--tp-size",
            "8",
            "--kv-cache-mib",
            "256",
            "--max-tokens",
            "3",
            "--prompt-ids",
            "1",
            "2",
            "3",
            "--repeat",
            "5",
            "--time-ri-joined",
            "--ri-join-experts",
            "--ri-join-attention",
            "--ri-device-routes",
            "--ri-int8",
            *lab.args.ri_int8,
            "--ri-fused-bridge",
            str(lab.rig.path),
        ]
        monkeypatch.setattr(sys, "argv", args)
        monkeypatch.setitem(sys.modules, "check_environment", NS(check=lambda: None))
        clock = iter([1, 31, 32, 44, 45, 48, 49, 54, 55, 56])
        monkeypatch.setattr(probe, "time", NS(perf_counter=lambda: next(clock)))

        def rpc(name, args=()):
            result = lab.collective_rpc(name, args)
            return result[:-1] if name == "release_fast_910a" and release_failure else result

        def generate(inputs, params, use_tqdm):
            assert inputs == [{"prompt_token_ids": [1, 2, 3]}] and params.temperature == 0 and not use_tqdm
            lab.run()
            return [NS(outputs=[NS(token_ids=[11, 22, 33], finish_reason="length")])]

        def create(**kwargs):
            assert not kwargs["enable_prefix_caching"] and kwargs["max_num_seqs"] == 1
            return NS(collective_rpc=rpc, generate=generate)

        monkeypatch.setitem(sys.modules, "vllm", NS(LLM=create, SamplingParams=NS))
        if release_failure:
            with pytest.raises(RuntimeError, match="release"):
                probe.main()
            assert "RI_JOINED_TIMING" not in capsys.readouterr().out
        else:
            probe.main()
            out = capsys.readouterr().out
            assert out.index("FAST_RELEASED") < out.index("RI_JOINED_TIMING")
            data = json.loads(out.split("RI_JOINED_TIMING ")[1])
            assert data["checked_s"] == 30 and data["warmup_s"] == 12
            assert data["samples_s"] == [3, 5, 1] and data["median_s"] == 3 and data["tokens_per_s"] == 1
        assert lab.calls.count("arm_ri_reuse_910a") == 4 and lab.calls[-1] == "release_fast_910a"
