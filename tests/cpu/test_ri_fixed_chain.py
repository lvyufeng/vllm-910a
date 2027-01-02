# SPDX-License-Identifier: Apache-2.0
"""Fixed-grid prompt and exact-size decode on the same TP8 expert shards."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from test_live_int8_ri import _case
from test_ri_gdn_attention import KEY, TAIL, PagedLab, fast
from test_ri_int8_prompt import Experts, _emulate, prompt
from test_ri_pair_int8 import _live


BRIDGE = "ri_joined_bridge"


class FixedLab(PagedLab):
    fixed = True

    def __init__(self, patch, stack, root, *, vote=None, **kwargs):
        self.tags, self.grids = [], []
        self.verdict = vote or (lambda tag: tag is not None)
        super().__init__(patch, stack, root, join=True, **kwargs)
        self.args.ri_int8_prompt = True
        self.args.max_num_batched_tokens = 16
        self.cfg = fast.configuration(self.args)
        self.key = "ri_int8_mtp_prompt_routes" if self.mtp else "ri_int8_prompt_routes"
        assert self.cfg.keys() == {self.key, KEY, TAIL, BRIDGE}

    def _reader(self, i, bank):
        op = Experts()
        op.lib, op.stream, op.routes = self.rig.moe, self.rig.stream, bank
        op.stream.synchronize = lambda: None
        op.lib.moe_run = lambda *args: 0
        op.site = i
        return prompt.FixedPromptExpert(op, True, site=i, vote=self.vote, routes=bank, record=self.record_grid)

    def vote(self, tag):
        self.tags.append(None if tag is None else (tag[:3], len(tag), self.private_calls, self.upstream_calls))
        return self.verdict(tag)

    @contextmanager
    def record_grid(self, grid):
        if grid.n <= 2:
            # Only position zero (the PLE boundary) uses a local decode graph.
            assert grid.op.site == 0
            with _live(grid) as replay:
                yield replay
            return
        assert grid.n == 16
        self.grids.append(grid)
        x, ids, weights = grid.tensors[:3]
        scratch = grid.tensors[7:12]
        out, extent = grid.tensors[12:14]

        def execute():
            n = int(extent[0])
            assert 3 <= n <= 16
            out[:n].copy_(_emulate(scratch, n, x, ids, weights))
            if self.fault == "inactive" and grid.op.site == 1:
                out[n, 0] = 1

        yield execute

    def request(self, rows, seq):
        self.slots = ((2, 5) if seq % 2 else (3, 6))[: 1 + int(self.mtp)]
        # The proposal model can run fewer steps than the target.
        for pos, n in enumerate((rows, 2, 1, 2) if self.mtp else (rows, 1, 1)):
            self.resume = 2 if self.mtp and pos == 2 else 1
            self.step(n, seq * 100 + pos)
            if self.mtp and pos < 3:
                self.step(n, seq * 100 + pos + 10, draft=True)
        assert all(torch.equal(raw, expected) for raw, expected, _, _ in self.pool.values())
        _, report = self.worker.fast_stats_910a()
        return report


@pytest.mark.parametrize("mtp", [False, True])
def test_prompt_decode_prompt_reuses_mutually_disjoint_grids(monkeypatch, tmp_path, mtp):
    with ExitStack() as stack, torch.inference_mode():
        lab = FixedLab(monkeypatch, stack, tmp_path, mtp=mtp)
        lab.start()
        prior = saved = None
        for seq, n in enumerate((3, 16, 5, 5), 1):
            report = lab.request(n, seq)
            replies = [(rank, deepcopy(report)) for rank in range(8)]
            previous = prior
            prior = fast.validate_reports(replies, 8, lab.cfg, True, previous, prompt_rows=n)
            stats, bridge = report[lab.key], report[BRIDGE]
            assert stats["prompt_changes"] == min(seq - 1, 2)
            assert bridge["prompt_transitions"] == (39 + mtp) * seq
            assert bridge["route_preflights"] == bridge["calls"] == lab.rig.replays == (119 if mtp else 78) * seq
            assert stats["route_graphs"] == (3 if mtp else 2)
            assert stats["prompt_graphs"] == 40 and stats["prompt_replays"] == 40 * seq
            assert stats["prompt_tail_checks"] == 40 * (seq - int(seq >= 2))
            assert len(lab.grids) == 40 + mtp
            addresses = [tuple(t.data_ptr() for t in g.tensors) for g in lab.grids]
            if saved is not None:
                assert saved == addresses
            saved = addresses
            for grid in lab.grids:
                assert all((tensor[end:] == -128).all() for tensor, end in grid.writes(n))
                assert not grid.ids[n:].count_nonzero() and not grid.x[n:].count_nonzero()
            if mtp:
                assert lab.target.graphs[0].routes is not lab.draft.graphs[0].routes
                assert stats["draft_prompt_graphs"] == 1
                assert stats["draft_expert_shapes"]["2"] == seq
                assert stats["expert_shapes"]["2"] == 80 * seq
                assert stats["draft_prompt_changes"] == stats["prompt_changes"]
            assert len(lab.tags) == stats["calls"] + stats.get("draft_calls", 0)
        for k in ("prompt_transitions", "route_preflights"):
            bad = deepcopy(replies)
            for _, r in bad:
                r[BRIDGE][k] -= 1
            with pytest.raises(RuntimeError, match="expert/HC bridge"):
                fast.validate_reports(bad, 8, lab.cfg, True, previous, prompt_rows=n)
        broken = deepcopy(report)
        broken[lab.key]["expert_shapes"]["1"] += 40
        assert not fast._joined_coverage(bridge, broken, mtp)
        lab.close()
        assert all(g.join is g._joined is None for g in lab.target.graphs)


def test_only_full_verified_combination_and_disjoint_libraries(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = FixedLab(monkeypatch, stack, tmp_path)
        args = lab.args
        for key, value in dict(
            ri_join_experts=False,
            ri_join_attention=False,
            ri_fused_gdn_tail=None,
            ri_device_routes=False,
            check_fast=False,
            ri_prompt=True,
            ri_projection=True,
            ri_gdn=True,
            tp_size=4,
            interleave_ids=[1, 2],
            check_mtp_handoff=args.ri_int8,
        ).items():
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(args), **{key: value})))
        for missing in (TAIL, BRIDGE, KEY):
            with pytest.raises(ValueError):
                lab.worker.install_fast_910a({k: v for k, v in lab.cfg.items() if k != missing}, True)
        with pytest.raises(ValueError):
            lab.worker.install_fast_910a(dict(lab.cfg, ri_int8_mtp_routes=lab.cfg[lab.key]), True)
        with pytest.raises(ValueError, match="distinct"):
            lab.worker.install_fast_910a(dict(lab.cfg, **{TAIL: (args.ri_int8[1], lab.cfg[TAIL][1])}), True)
        assert not lab.events
        assert fast.configuration(NS(**dict(vars(args), ri_qsa=True))) == dict(lab.cfg, ri_qsa=True)


def dispatch(lab, n, seed, *, corrupt=None):
    # Focus on the first joined expert after PLE. Drive the same three
    # boundaries as the real runner; do not submit a sum after rejection.
    site = lab.parent.sites[0]
    reader = site.reader
    x, weights, ids = _case(n, seed)
    if corrupt == "route":
        ids[0, 0] ^= 1
    if corrupt == "invalid":
        ids[-1, 0] = 256
    if corrupt == "weight":
        weights.view(torch.int16)[0, 0] ^= 256
    if corrupt == "site":
        reader.site += 1
    if corrupt == "workspace":
        reader.op.act = reader.op.act.clone()
    if corrupt == "shared":
        site.owner._fused_output_is_reduced = True
    if corrupt == "stale":
        reader.graphs[16].params[0].data = reader.graphs[16].params[0].clone()
    if corrupt == "prompt_extent":
        reader.graphs[16].params[0][0] += 1
    if corrupt in ("warmup_route", "capture_extent", "capture_error"):
        lab.rig.corrupt = corrupt
    if n <= 2:
        hidden = x.repeat(1, 4)
        lab.parent.pending = (0, lab.ctx, hidden, hidden[:, :4])
    site.shared.prepare_input_before_routed(x)
    layer = site.owner.routed_experts
    return layer.quant_method.apply(layer, x, weights, ids).routed_out


@pytest.mark.parametrize(
    "fault",
    [
        "inactive",
        "no_prompt",
        "workspace",
        "stale",
        "prompt_extent",
        "site",
        "invalid",
        "shared",
        "repeat_prompt",
        "peer",
        "post_vote",
    ],
)
def test_reader_rejection_casts_exactly_one_vote(monkeypatch, tmp_path, fault):
    with ExitStack() as stack, torch.inference_mode():
        lab = FixedLab(monkeypatch, stack, tmp_path)
        lab.start()
        if fault not in ("inactive", "no_prompt"):
            dispatch(lab, 3, 1)
        if fault == "peer":
            lab.verdict = lambda t: False
        if fault == "post_vote":
            lab.rig.corrupt = "routed"
        lab.fault = fault
        before = len(lab.tags)
        with pytest.raises((ValueError, RuntimeError)):
            dispatch(lab, 5 if fault in ("inactive", "repeat_prompt") else 2, 2, corrupt=fault)
        assert len(lab.tags) == before + 1
        assert (lab.tags[-1] is not None) == (fault in ("peer", "post_vote"))
        assert lab.parent.sites[0].reader.closed
        assert not lab.parent.checked and not lab.parent.joins
        if fault != "post_vote":
            assert lab.private_calls == lab.upstream_calls == 0
        lab.close()


@pytest.mark.parametrize("fault,submissions", [("warmup_route", 1), ("capture_extent", 2), ("capture_error", 2)])
def test_recording_damage_stops_before_eager_sum(monkeypatch, tmp_path, fault, submissions):
    with ExitStack() as stack, torch.inference_mode():
        lab = FixedLab(monkeypatch, stack, tmp_path)
        lab.start()
        dispatch(lab, 16, 1)
        with pytest.raises(RuntimeError, match="Attention bridge expert"):
            dispatch(lab, 1, 2, corrupt=fault)
        assert len(lab.tags) == 2 and lab.tags[-1] is not None
        assert lab.private_calls == submissions and lab.upstream_calls == 0
        assert not lab.parent.graphs and not lab.parent.checked and not lab.rig.replays
        assert lab.check.closed and lab.parent.sites[0].reader.closed
        lab.close()
