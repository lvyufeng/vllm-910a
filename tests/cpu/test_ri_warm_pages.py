# SPDX-License-Identifier: Apache-2.0
"""Qualified single-pass GDN commits through the real worker extension."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from test_ri_gdn_attention import KEY, TAIL, PagedLab, fast
from test_ri_warm import BRIDGE, WARM, RepeatLab, assert_same


class WarmPages(RepeatLab, PagedLab):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.cfg.keys() == {self.key, KEY, BRIDGE, WARM, TAIL}
        # Repeat the model inputs, never the state pools or the returned core.
        for i, (raw, expected, ref, inputs) in self.pool.items():
            batches = {n: inputs(n) for n in (1, 2, 3)}
            self.pool[i] = raw, expected, ref, lambda n, b=batches: tuple(x.clone() for x in b[n])

    def schedule(self, request):
        if request > 1:
            self.worker.arm_ri_reuse_910a(request)
        # Different physical page numbers across ranks. Even ranks alternate
        # assignments; odd ranks keep theirs, so even remap counts can differ.
        self.slots = ((2, 5) if request % 2 or self.tp.rank_in_group % 2 else (3, 6))[: 1 + self.mtp]
        self.resume = 1

    def step(self, n, seed, *, draft=False):
        self.resume = 2 if self.mtp and seed == 120 else 1
        return super().step(n, seed, draft=draft)

    @contextmanager
    def record_tail(self, region, **kwargs):
        with super().record_tail(region, **kwargs) as launch:

            def replay():
                if self.fault == "skipped":
                    return
                launch()
                if self.fault == "unused":
                    region.pools[1][self.slots[1]].zero_()
                if self.fault == "window":
                    region.wide[-1].zero_()
                if self.fault == "raw":
                    region.ssm.steps[0].raw.view(torch.int32)[0, 0, 0] ^= 1
                if self.fault == "page_write":
                    region.pools[1][self.slots[0]].zero_()

            yield replay

    def close(self):
        super().close()
        assert not self.tail.proofs


@pytest.mark.parametrize("mtp", [False, True])
def test_qualified_page_commits_match_all_pool_bytes(monkeypatch, tmp_path, mtp):
    with ExitStack() as stack, torch.inference_mode():
        lab = WarmPages(monkeypatch, stack, tmp_path, mtp=mtp)
        lab.start()
        prior = None
        for request in range(1, 6):
            lab.schedule(request)
            results = lab.run()
            if request == 1:
                first = results
                checked = lab.driver.eager.stats().copy()
                assert len(lab.tail.proofs) == 60
                assert len(lab.tail.graphs) == 30 * (1 + mtp)
            else:
                assert_same(first, results)
                assert lab.driver.eager.stats() == checked
                assert all(write for _, _, write in lab.runs[-60:])
            assert all(torch.equal(raw, expected) for raw, expected, _, _ in lab.pool.values())
            previous = lab.validate(lab.reports(), prior)
            stats = previous[0][TAIL]
            assert previous[0][WARM]["page_reuses"] == 60 * (request - 1)
            assert previous[0][WARM]["pages"] == ([[2, 2, 0], [1, 2, 1]] if mtp else [[1, 1, 0]] * 2)
            assert stats["calls"] == stats["hc_handoffs"] == previous[0][KEY]["gdn_calls"] == 60 * request
            assert stats["remaps"] == 30 * (request - 1) and stats["second_column"] == 30 * request * mtp
            assert stats["verify_calls"] == stats["eager_segments"] == 60 and stats["hc_checks"] == 120
            assert stats["raw_checks"] == 2 * stats["eager_rows"] == 60 * (2 + mtp)
            assert lab.driver.lib.steps == (request + 1) * stats["eager_rows"]
            assert stats["replays"] == len(lab.runs) == 60 * (request + 1)
            assert lab.upstream_calls == 3 * (80 + 2 * mtp) + (request - 1) * (82 + 2 * mtp)
            assert lab.private_calls == (158 + 4 * mtp) * (1 + mtp + request) + 60
            prior = previous
        lab.close()


def test_repeated_two_row_graph_handles_rejection_and_terminal_acceptance(monkeypatch, tmp_path):
    with ExitStack() as stack, torch.inference_mode():
        lab = WarmPages(monkeypatch, stack, tmp_path)
        lab.start()
        lab.metrics = dict(draft_tokens=2, verified_tokens=2, accepted_tokens=1, rejected_tokens=1)
        prior = None
        for request in (1, 2):
            lab.schedule(request)
            outputs = []
            # Reject the first proposal, consume the first column again, then
            # accept the final proposal with no successor to observe its column.
            for n, seed in ((3, 100), (2, 110), (2, 130)):
                for draft in (False, True):
                    outputs.extend(lab.step(n, seed + draft, draft=draft))
            if request == 1:
                first = [t.clone() for t in outputs]
            else:
                assert_same(first, outputs)
            prior = lab.validate(lab.reports(), prior)
            assert prior[0][WARM]["pages"] == [[2, 2, 0], [2, 2, 0]]
            assert prior[0][TAIL]["graphs"] == 30 and len(lab.tail.proofs) == 60
            assert all(torch.equal(raw, expected) for raw, expected, _, _ in lab.pool.values())
        lab.close()


def test_timing_labels_the_checked_paging_mode_and_rejects_mixed_series():
    from tools.ri_warm_910a import Timing

    engine = NS(collective_rpc=lambda *a, **k: list(range(8)))
    timer = Timing([1, 2, 3], 2, 5, False)
    for request in range(1, 6):
        reports = {i: {WARM: {"request": request}, TAIL: {}} for i in range(8)}
        timer.accept(engine, reports, [1, 2, 3], [4, 5], None, 1.0)
    assert timer.summary()["paged_gdn"] is True
    timer = Timing([1, 2, 3], 2, 5, False)
    reports = {i: {WARM: {"request": 1}, TAIL: {}} for i in range(8)}
    del reports[6][TAIL]
    with pytest.raises(RuntimeError, match="paging mode"):
        timer.accept(engine, reports, [1, 2, 3], [4, 5], None, 1.0)


def test_worker_and_driver_reject_incomplete_page_evidence(monkeypatch, tmp_path):
    with ExitStack() as stack, torch.inference_mode():
        lab = WarmPages(monkeypatch, stack, tmp_path)
        for key, value in (
            ("ri_join_attention", False),
            ("ri_join_experts", False),
            ("ri_qsa", True),
            ("ri_int8_prompt", True),
            ("ri_fused_gdn_tail", lab.args.ri_int8),
        ):
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(lab.args), **{key: value})))
        with pytest.raises(ValueError, match="distinct"):
            lab.worker.install_fast_910a(dict(lab.cfg, ri_fused_gdn_tail=lab.args.ri_int8), False)
        assert not lab.events
        lab.start()
        lab.run()
        first = lab.reports()
        prior = lab.validate(first)
        # Length three is plausible either after one acceptance or after a
        # rejection and a final token. Only the recovery column distinguishes them.
        short = dict(lab.cfg, ri_warm=(3, 3, 5))
        fast.validate_reports(first, 8, short, False, prompt_rows=3, output_rows=3, metrics=lab.metrics)
        with pytest.raises(RuntimeError, match="MTP decisions"):
            fast.validate_reports(
                first,
                8,
                short,
                False,
                prompt_rows=3,
                output_rows=3,
                metrics=dict(lab.metrics, accepted_tokens=0, rejected_tokens=1),
            )
        lab.schedule(2)
        lab.run()
        copies = lab.reports()
        lab.validate(copies, prior)
        for name, key in (
            (TAIL, "hc_checks"),
            (TAIL, "hc_handoffs"),
            (TAIL, "replays"),
            (TAIL, "raw_checks"),
            (TAIL, "max_abs_raw"),
            (TAIL, "remaps"),
            (TAIL, "second_column"),
            (TAIL, "verify_calls"),
            (WARM, "page_reuses"),
            (WARM, "pages"),
            (lab.key, "first_checks"),
        ):
            changed = deepcopy(copies)
            for _, report in changed:
                fields = report[name]
                if key == "pages":
                    fields[key][-1][-1] = 0
                elif key == "first_checks":
                    del fields[key]
                else:
                    fields[key] += 60
            with pytest.raises(RuntimeError):
                lab.validate(changed, prior)
        lab.tail.proofs.popitem()
        with pytest.raises(RuntimeError, match="arm"):
            lab.worker.arm_ri_reuse_910a(3)
        lab.close()


def prepare_tail(lab):
    lab.schedule(2)
    for n, seed in ((3, 100), (2, 110)):
        lab.step(n, seed)
        lab.step(n, seed + 1, draft=True)
    return lab.pool[0][0].clone()


@pytest.mark.parametrize(
    "fault",
    [
        "offset",
        "history",
        "skipped",
        "raw",
        "prefix",
        "scale",
        "commit",
        "window",
        "unused",
        "page_write",
        "async",
        "post_page",
        "post_hc",
        "mutate",
        "rebind",
        "core_view",
    ],
)
def test_bad_reuse_restores_current_page_pair_until_consumer(monkeypatch, tmp_path, fault):
    with ExitStack() as stack, torch.inference_mode():
        lab = WarmPages(monkeypatch, stack, tmp_path)
        lab.start()
        lab.run()
        lab.validate(lab.reports())
        before = prepare_tail(lab)
        private, normal = lab.private_calls, lab.upstream_calls
        if fault == "history":
            # A valid slot and offset cannot authorize stale cache contents.
            lab.blocks.layers[0].linear_attn.kv_cache[1][lab.slots[1]].zero_()
            before = lab.pool[0][0].clone()
        lab.fault = fault
        with pytest.raises(RuntimeError, match="Attention bridge"):
            lab.step(1, 121 if fault == "offset" else 120)
        assert torch.equal(lab.pool[0][0], before)
        assert lab.upstream_calls == normal
        assert lab.private_calls == private + int(fault not in ("offset", "history", "skipped"))
        assert lab.tail.handoffs == 90 and lab.tail.closed and lab.tail.receipt is None
        with pytest.raises(RuntimeError):
            lab.worker.fast_stats_910a()
        lab.close()


def test_release_rolls_back_outstanding_repeated_write(monkeypatch, tmp_path):
    with ExitStack() as stack:
        with torch.inference_mode():
            lab = WarmPages(monkeypatch, stack, tmp_path)
            lab.start()
            lab.run()
            lab.validate(lab.reports())
            before = prepare_tail(lab)
            lab.resume = 2
            b = lab.blocks.layers[0]
            gen = torch.Generator().manual_seed(120)
            _, mixed, _ = b.attn_hyper_connection.mix(torch.randn(1, 8192, generator=gen).half())
            core = lab.gated(0, mixed)
            b.linear_attn.out_proj.forward(core)
            assert lab.tail.receipt is not None and not torch.equal(lab.pool[0][0], before)
        lab.close()
        assert torch.equal(lab.pool[0][0], before)
