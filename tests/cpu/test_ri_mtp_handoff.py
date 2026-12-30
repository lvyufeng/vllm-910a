# SPDX-License-Identifier: Apache-2.0
"""Drive both recordings through v2's 910A shift, rejection and state-update code.

Model weights, head scores, ACL recordings and NPU kernels are simulated.
"""

import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from test_fast_paths import options
from test_live_int8_ri import FakeExperts, FakeHead, _case, _record_guard
from test_ri_draft_int8 import _record, _rig
from test_ri_native_bridge import make_rig
from test_ri_native_pair import Lab, _fields
from test_ri_pair_int8 import _live
from test_steps import METRICS, OUTPUT, PROMPT, Runner, spec
from tools import fast_worker_910a as fast
from tools import probe_ri_draft_tp8_910a as draft
from tools import ri_int8_910a as int8
from tools import ri_mtp_handoff_910a as joint


READER = "ri_int8_mtp_routes"
KEY = "mtp_handoff"


def _options(root):
    paths = [root / f"{name}.so" for name in ("expert", "head", "gdn", "hc")]
    for p in paths:
        p.touch()
    e, h, g, c = map(str, paths)
    args = options("--ri-int8", e, h, "--ri-device-routes", "--check-fast", "--check-mtp-handoff", g, c)
    args.mtp, args.interleave_ids = True, [2, 0, 1, 2]
    return args


class _Head(FakeHead):
    hidden, vocab = 2048, 10

    def __call__(self, x):
        self.params.setdefault(len(x), (torch.tensor([len(x), 2048]),))
        return x[:, :10].float()


@contextmanager
def _record_head(graph):
    yield lambda: graph.out.copy_(graph.x[:, :10].float())


class _Processor(torch.nn.Module):
    def forward(self, head, x):
        scores = self.projection_hook(head, x, None)
        # Use known greedy winners to force acceptance, rejection and clipping.
        return scores.zero_().scatter_(1, torch.tensor(self.winners)[:, None], 4)


def _head(stack, live, head, stream):
    op = _Head()
    op.stream = stream
    live.head = head
    live.processor = _Processor()
    live.head_replay = int8.HeadReplay(op, True, record=_record_head)
    stack.callback(live.head_replay.close)
    live.head_hook = int8._HeadCall(head, live.head_replay, None)
    live.processor.projection_hook = live.head_hook
    live.stats = partial(int8._LiveInt8.stats, live)


class _Predictor(torch.nn.Module):
    def forward(self, *, input_ids, positions, hidden_states, inputs_embeds=None):
        assert inputs_embeds is None
        block = self.model.layers[0]
        gated = hidden_states[:, :512].contiguous()
        attn, _ = block.self_attn.o_proj(gated)
        mixed = block.mlp_hyper_connection.combine_and_mix(
            hidden_states, attn, self.draw(len(gated), 272)[:, 256:260]
        )
        hidden, x, inj = mixed
        final = self.model.hyper_connection_mixer
        result = final.combine_and_mix(hidden, block.mlp(x), inj)
        assert result is final.result
        return result[1], result[0]


class _Speculator:
    num_speculative_steps = 1
    fault = None

    def __init__(self, model):
        self.model = model
        self.last_token_indices = torch.zeros(1, dtype=torch.long)
        self.buffers = NS(
            input_ids=torch.zeros(16, dtype=torch.long),
            positions=torch.zeros(16, dtype=torch.long),
            query_start_loc=torch.zeros(2),
            seq_lens=torch.zeros(1),
        )

    def propose(self, batch, md, slots, hidden, aux, sampled, rejected, last, *args, num_speculative_tokens):
        self.buffers.input_ids.fill_(-20)
        self.buffers.positions.fill_(-30)
        spec.prepare_prefill_inputs(
            self.last_token_indices, torch.zeros(1), self.buffers, batch, sampled, rejected, last, torch.zeros(1), 1
        )
        n = batch.num_tokens
        source = hidden.clone()
        if self.fault == "shift":
            self.buffers.input_ids[0] += 1
        if self.fault == "predictor":
            source.neg_()
        if self.fault == "index":
            self.last_token_indices[0] = n - 1
        sample, _ = self.model(
            input_ids=self.buffers.input_ids[:n],
            positions=self.buffers.positions[:n],
            hidden_states=source,
            inputs_embeds=None,
        )
        if not num_speculative_tokens:
            self.result = torch.tensor([[-1]])
        else:
            selection = sample[self.last_token_indices] if self.fault != "logits" else sample[-1:]
            scores = self.model.logits_processor(self.model.lm_head, selection)
            self.result = scores.argmax(-1).view(1, 1)
            if self.fault == "token":
                self.result += 1
        return self.result


class _Target(Runner):
    def sample(self, hidden, batch, grammar):
        # Use the real test sampler (including the overlay's greedy rejection
        # function). Only redirect its identity projection to the head reader.
        self.model = NS(logits_processor=partial(self.base.logits_processor, self.base.lm_head))
        try:
            selected = hidden[batch.logits_indices]
            if self.speculator.fault == "target logits":
                selected.neg_()
            self.result = super().sample(selected, batch, grammar)
            return self.result
        finally:
            self.model = self.base


class Trial:
    def __init__(self, patch, stack, root, rank=0, *, agree=None, live=None, pair_sum=None, draft_sum=None):
        rig = self.rig = _rig(patch)
        lab = self.lab = Lab(
            patch, stack, make_rig(patch, root), rank, agree=agree, live_sum=live, private_sum=pair_sum
        )
        rig.stream = rig.op.stream = lab.stream
        self.events = []
        self.cfg = fast.configuration(_options(root))
        tp = sys.modules["vllm.distributed"].get_tp_group()
        tp.rank_in_group = rank
        domain = joint.segment._domain
        self.private = self.upstream = 0

        def reduce(x):
            self.private += 1
            return draft_sum(x) if draft_sum else x * 8

        def eager(x):
            self.upstream += 1
            return live(x) if live else x.mul_(8)

        def create(scope, group):
            assert group is tp and len(self.events) < 2
            name = ("pair", "draft")[len(self.events)]
            self.events.append(name)
            scope.callback(self.events.append, "close " + name)
            reduction, ctx, vote = domain(scope, group)
            return (reduction if name == "pair" else reduce), ctx, vote

        patch.setattr(joint.segment, "_domain", create)
        if agree is None:
            patch.setattr(joint, "worker_vote", lambda: lambda tag: tag is not None)
        else:
            tp.cpu_group = torch.distributed.group.WORLD
        self.worker = fast.FastWorker()
        self.runner = runner = self.worker.model_runner = _Target()
        self.worker.rank = rank
        shared_head = object()
        core = lab.runner.get_model().model
        core.hyper_connection_mixer = draft._Mixer(lab.hc, draft.synth._random("cpu", 752), "cpu", final=True)
        self.buffer = torch.zeros(16, 8192).half()
        target = lab.live
        # The remaining 38 expert readers only, not 38 simulated decoder blocks.
        for i, graph in enumerate(target.graphs):
            if graph is not None:
                continue
            op = FakeExperts()
            op.stream = lab.stream
            graph = target.graphs[i] = int8.ExpertReplay(op, True, routes=lab.bank, record=_live)
            stack.callback(graph.close)
            layer = NS(quant_method=NS(apply=None))
            target.hooks[i] = layer.quant_method.apply = int8._RoutedCall(layer, graph, NS)
        _head(stack, target, shared_head, lab.stream)
        runner.base = runner.model = NS(
            model=core,
            logits_processor=target.processor,
            lm_head=shared_head,
            get_mtp_target_hidden_states=lambda: self.buffer,
        )
        bank = self.bank = int8.DeviceRoutes(rig.op.device, record=_record_guard)
        stack.callback(bank.close)
        reader = int8.ExpertReplay(rig.op, True, routes=bank, record=_live)
        stack.callback(reader.close)
        block, final = draft._model(lab.hc, rank, reader, eager)
        block.linear_attn = NS(out_proj=NS())
        _fields(block)
        block.layer_type = "indexed_attention"
        proj = block.self_attn.o_proj
        proj.tp_rank, proj.tp_size = rank, 8
        proj.input_is_parallel = proj.reduce_results = proj.return_bias = True
        predictor = _Predictor()
        predictor.model = NS(
            layers=[block], hyper_connection_mixer=final, num_mtp_layers=1, use_hc_sequence_parallel=False
        )
        predictor.draw = draft.synth._random("cpu", 124)
        runner.speculator = _Speculator(predictor)
        hook = block.mlp.experts.routed_experts.quant_method.apply
        suffix = NS(closed=False, hooks=[hook], graphs=[reader])
        _head(stack, suffix, shared_head, lab.stream)
        predictor.logits_processor, predictor.lm_head = suffix.processor, shared_head
        self.live = int8._Speculative(target, suffix)

        def install(scope, owner, moe, head, verify, *, device_routes):
            assert owner is runner and verify and device_routes and (moe, head) == self.cfg[READER]
            scope.callback(self.events.append, "readers")
            return self.live

        patch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
        patch.setitem(sys.modules, "ri_int8_910a", NS(attach_mtp=install))
        patch.setitem(sys.modules, "ri_mtp_handoff_910a", joint)
        stack.callback(self.worker.release_fast_910a)

    def start(self):
        assert self.worker.install_fast_910a(dict(reversed(self.cfg.items())), True) == self.worker.rank
        self.check = self.worker._fast_ops[KEY]
        self.lab.check = self.check.target
        self.check.target.record = self.lab.record
        self.check.suffix.record = partial(_record, self.rig)

    def step(self, ids, winners, proposal, *, swap=False, fault=None):
        runner = self.runner
        speculator = runner.speculator
        speculator.fault = fault
        n = len(ids)
        fresh = n > 2
        if fresh:
            runner.req_states = Runner().req_states
            runner.req_states.total_len.gpu[0] = n
            runner.req_states.all_token_ids.gpu[0, :n] = torch.tensor(ids)
            runner.model_state.num_accepted_tokens_gpu.fill_(1)
        start = int(runner.req_states.num_computed_tokens.gpu[0])
        batch = NS(
            num_reqs=1,
            num_tokens=n,
            num_tokens_after_padding=n,
            num_draft_tokens=len(winners) - 1,
            idx_mapping=torch.tensor([0]),
            input_ids=torch.tensor(ids),
            positions=torch.arange(start, start + n),
            logits_indices=torch.arange(n - len(winners), n),
            seq_lens=torch.tensor([start + n]),
            query_start_loc=torch.tensor([0, n]),
        )
        resume = int(runner.model_state.num_accepted_tokens_gpu[0])
        self.lab.step(n, 1 if fault == "column" else resume, fresh=fresh, swap=swap)
        x, weights, routes = _case(n, start)
        for i, hook in enumerate(self.live.target.hooks):
            if i not in (4, 5):
                hook(hook.layer, x, weights, routes)
        result = runner.model.model.hyper_connection_mixer.combine_and_mix(*self.lab.snapshots[1][0])
        self.buffer[:n].copy_(result[0])
        if fault == "buffer":
            self.buffer[0].neg_()
        runner.model.logits_processor.winners = winners
        sampled = runner.sample(result[1], batch, None)
        assert runner.result is sampled
        output, count, rejected = sampled
        runner.postprocess_sampled(
            batch.idx_mapping, output.sampled_token_ids, count, rejected, batch.query_start_loc
        )
        speculator.model.logits_processor.winners = [proposal]
        feedback = self.buffer[:n]
        got = speculator.propose(
            batch,
            None,
            None,
            -feedback if fault == "feedback" else feedback,
            None,
            count,
            rejected,
            runner.req_states.last_sampled_tokens,
            num_speculative_tokens=int(proposal is not None),
        )
        assert got is speculator.result and got.item() == (-1 if proposal is None else proposal)
        batch.input_ids.fill_(-1)
        batch.positions.fill_(-1)
        return output.sampled_token_ids[0, : count[0]].tolist()

    def run(self, prompt=PROMPT):
        assert self.step(prompt, [3], 4) == [3]
        assert self.step([3, 4], [4, 5], 9) == [4, 5]
        assert self.step([5, 9], [6, 0], 7, swap=True) == [6]
        assert self.step([6, 7], [7, 8], None, swap=True) == [7, 8]
        assert self.step([8], [9], None, swap=True) == [9]
        rank, report = self.worker.fast_stats_910a(prompt, OUTPUT, METRICS)
        assert report[KEY]["schedule"] == [[len(prompt), 0, 1], [2, 0, 1], [2, 1, 1], [2, 0, 0], [1, 0, 0]]
        assert report[KEY]["coverage"] == dict(
            steps=5,
            feedback_rows=len(prompt) + 7,
            draft_heads=3,
            second_column=2,
            extra_worker_steps=1,
            trimmed_tokens=1,
        )
        assert self.check.records == [] and self.check.proposal is None
        return rank, report

    def closed(self):
        self.worker.release_fast_910a()
        assert self.lab.opened == self.lab.closed and self.rig.opened == self.rig.released
        assert self.events == ["pair", "draft", "close draft", "close pair", "readers"]
        assert all("forward" not in vars(b) for b in self.lab.blocks)
        assert "sample" not in vars(self.runner) and "propose" not in vars(self.runner.speculator)
        assert "combine_and_mix" not in vars(self.runner.base.model.hyper_connection_mixer)
        assert "stage" not in vars(self.bank) and "stage" not in vars(self.lab.bank)
        assert not self.live.draft.processor._forward_hooks and not self.live.target.processor._forward_hooks
        assert not self.live.target.processor._forward_pre_hooks


@pytest.fixture
def trial(monkeypatch, tmp_path):
    with ExitStack() as stack:
        t = Trial(monkeypatch, stack, tmp_path)
        yield t
        t.closed()
    assert t.lab.bank.closed and t.bank.closed


def test_handoff_with_real_rollback_and_expert_readers(trial):
    trial.start()
    with pytest.raises(RuntimeError, match="already installed"):
        trial.start()
    prior = None
    for prompt in (PROMPT, [2, 0, 1, 2], PROMPT):
        _, report = trial.run(prompt)
        ranks = [(i, deepcopy(report)) for i in range(8)]
        check = partial(
            fast.validate_reports,
            tp=8,
            options=trial.cfg,
            verify=True,
            previous=prior,
            prompt_rows=len(prompt),
            output_rows=len(OUTPUT),
            metrics=METRICS,
        )
        verified = check(ranks)
        for path in (
            (KEY, "request"),
            (KEY, "schedule", 2, 1),
            (KEY, "coverage", "trimmed_tokens"),
            (KEY, "draft_int8", "route_snapshots"),
            (KEY, "native_pair_int8", "second_column"),
            (KEY, "native_pair_int8", "gdn_raw_checks"),
            (READER, "draft_head_calls"),
            (READER, "head_rows"),
        ):
            bad = deepcopy(ranks)
            item = bad[6][1]
            for k in path[:-1]:
                item = item[k]
            item[path[-1]] += 1
            with pytest.raises(RuntimeError):
                check(bad)
        with pytest.raises(RuntimeError):
            check(ranks, metrics=dict(METRICS, accepted_tokens=3))
        prior = verified
    assert trial.lab.opened == trial.rig.opened == 2
    assert trial.lab.replays == trial.rig.replays == 24


@pytest.mark.parametrize(
    "fault,match",
    [
        ("buffer", "target MTP buffer"),
        ("target logits", "selected target logits"),
        ("feedback", "target feedback"),
        ("predictor", "predictor HC input"),
        ("shift", "shifted draft"),
        ("index", "shifted draft"),
        ("logits", "selected draft"),
        ("token", "differs from greedy"),
        ("column", "stale GDN"),
        ("stale", "stale proposal"),
    ],
)
def test_no_credit_for_failed_step(trial, fault, match):
    trial.start()
    trial.step(PROMPT, [3], 4)
    trial.step([3, 4], [4, 5], 9)
    with pytest.raises(RuntimeError, match=match):
        trial.step([5, 1 if fault == "stale" else 9], [6, 0], 7, fault=fault)
    with pytest.raises(RuntimeError, match="unfinished"):
        trial.worker.fast_stats_910a(PROMPT, OUTPUT, METRICS)


def test_rollback_partial_install_preserves_existing_hook(trial):
    predictor = trial.runner.speculator.model
    predictor.forward = old = object()
    with pytest.raises(RuntimeError, match="existing forward"):
        trial.start()
    assert predictor.forward is old


def test_explicit_mode_only(tmp_path, monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    args = _options(tmp_path)
    cfg = fast.configuration(args)
    assert set(cfg) == {READER, KEY}
    for field, value in dict(
        ri_int8=None,
        mtp=False,
        real=False,
        check_fast=False,
        tp_size=4,
        prompt_ids=[1, 2],
        interleave_ids=[1],
        max_tokens=17,
        check_native_pair_int8=cfg[KEY],
        check_draft_int8=True,
        ri_device_routes=False,
        ri_int8_prompt=True,
        check_mtp_handoff=cfg[READER],
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{field: value})))
    for config, verify in (
        ({KEY: cfg[KEY]}, True),
        (cfg, False),
        (dict(cfg, draft_int8=READER), True),
        (dict(cfg, mtp_handoff=cfg[READER]), True),
    ):
        with pytest.raises(ValueError):
            fast.FastWorker().install_fast_910a(config, verify)
