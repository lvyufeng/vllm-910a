# SPDX-License-Identifier: Apache-2.0
"""CPU controls for the full 910A dense attention, gate and HC recording."""

import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_ri_attention_bridge import KEY, Lab, fast
from test_ri_fixed_chain import FixedLab
from tools import ri_qsa_bridge_910a as joined


QSA = "ri_join_qsa"
METRICS = dict(draft_tokens=2, verified_tokens=2, accepted_tokens=1, rejected_tokens=1)


class _Impl:
    scale = 1 / 16

    def forward(self, layer, query, pool, metadata, output, **kw):
        layer.lab.events_qsa.append("read")
        k, v = pool[:2]
        if layer.hnd:
            k, v = k.transpose(1, 2), v.transpose(1, 2)
        result = layer.lab.qsa.attend(
            query,
            k,
            v,
            metadata,
            None,
            kw["token_to_req"],
            kw["logical_positions"],
            kw["seq_lens"],
            self.scale,
            output,
            dense_width=layer.indexer.token_topk,
            fixed_qk=layer._910a_fixed_qk,
        )
        if layer.lab.fault == "oracle":
            result[0, 0, 0] += 1
        return result


class _Owner:
    attn_output_gate = True
    use_fused_qsa_prepare = fuse_indexer_projection = False
    head_dim = 256

    def __init__(self, lab, index, projection):
        self.lab, self.index, self.o_proj = lab, index, projection
        self.impl = _Impl()
        self.indexer = NS(skip_topk=False, token_topk=2048)
        self.num_heads = 16 // lab.tp.world_size
        self.num_kv_heads = self.num_heads // 2
        self._910a_fixed_qk = self.num_heads == 2 and index != 40
        self.hnd = (index // 4) % 2 == 1
        shape = (self.num_kv_heads, 128) if self.hnd else (128, self.num_kv_heads)
        self.slab = torch.full((4, 3, *shape, 256), float("nan"), dtype=torch.float16)
        self.kv_cache = self.slab[:, 0], self.slab[:, 2]

    def _project_qkv_gate(self, qkv, positions):
        qg, k, v = qkv.split((self.num_heads * 512, self.num_heads * 128, self.num_heads * 128), dim=-1)
        q, gate = qg.view(len(qkv), self.num_heads, 512).chunk(2, -1)
        return q.flatten(1), k, v, gate.flatten(1)

    def inputs(self, mixed):
        lab = self.lab
        n, length = len(mixed), lab.context_length
        page = lab.page
        positions = torch.arange(length - n, length)
        gen = torch.Generator().manual_seed(lab.seed + 100 * self.index + 1000 * lab.tp.rank_in_group)
        qkv = torch.randn(n, self.num_heads * 768, generator=gen).half() * 0.5
        qkv[:, :256].add_(mixed[:, :256] * 0.01)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(n, self.num_heads, 256)
        out = torch.empty_like(query)
        slots = positions + page * 128
        md = NS(num_actual_tokens=n, block_table=torch.tensor([[page, 0]]), slot_mapping=slots)
        lab.events_qsa.extend(["wait", "index", "write"])
        for cache, value in zip(self.kv_cache, (k, v), strict=True):
            lab.qsa.store(cache.transpose(1, 2) if self.hnd else cache, slots, value)
        if lab.fault == "slot":
            md.slot_mapping = slots + 1
        if lab.fault == "current":
            self.slab[page, 2].zero_()
        if lab.fault == "query":
            query = query.clone()
        if lab.fault == "sparse":
            self.indexer.skip_topk = True
        if lab.fault == "hole":
            positions[-1] -= 1
        snapshot = self.slab.view(torch.int16).clone()
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            md,
            out,
            token_to_req=torch.zeros_like(positions),
            logical_positions=positions,
            seq_lens=torch.tensor([length]),
            current_kv=(k, v),
            dcp_topk=None,
        )
        lab.events_qsa.append("save")
        assert torch.equal(self.slab.view(torch.int16), snapshot)
        lab.last = self, snapshot
        if lab.fault == "ungated":
            return out.flatten(1)
        if lab.fault == "logits":
            gate.add_(1)
        return out.flatten(1) * torch.sigmoid(gate)


class _Exercise:
    def __init__(self, patch, stack, root, **kw):
        super().__init__(patch, stack, root, **kw)
        self.qsa = load_overlay("models/qwen4_exp/qsa_910a.py")
        patch.setattr(sys.modules["vllm_ascend.models.qwen4_exp"], "qsa_910a", self.qsa, raising=False)
        self.args.ri_join_qsa = True
        self.args.max_num_batched_tokens = 16
        self.args.max_tokens = 3
        self.cfg = fast.configuration(self.args)
        self.qsites = {}
        self.events_qsa = []
        self.replayed = []
        self.page = 1
        self.context_length = 3
        self.seed = 25
        for i, block in enumerate(list(self.blocks.layers) + (list(self.predictor.layers) if self.mtp else [])):
            if hasattr(block, "self_attn"):
                owner = _Owner(self, i, block.self_attn.o_proj)
                self.qsites[i] = block.self_attn = owner

    def start(self):
        super().start()
        self.adapter = self.worker._fast_ops[QSA]
        assert self.check.qsa is self.adapter and self.qsa._dense_attention is None

    def gated(self, index, mixed):
        if index not in self.qsites:
            return super().gated(index, mixed)
        return self.qsites[index].inputs(mixed)

    @contextmanager
    def record(self, region, *, before_capture=None):
        if not isinstance(region, joined._Region):
            with super().record(region, before_capture=before_capture) as execute:
                yield execute
            return
        region.execution = NS(npu_stream=88)
        region.compute()
        before_capture()
        region.capture_stream = NS(npu_stream=95)
        self.rig.stream.npu_stream = 95
        try:
            region.compute()
        finally:
            self.rig.stream.npu_stream = 88
        warm, saved = self.rig.lib.descriptors[-2:]
        assert saved[0] != warm[0] and (warm[1], saved[1]) == (88, 95) and warm[2] == saved[2]
        pointers = saved[2]
        assert pointers == tuple(region.pointers)
        self.opened += 1
        fixed = region._storage()
        assert all(
            t.untyped_storage().data_ptr() != self.qsites[region.index].slab.untyped_storage().data_ptr()
            for t in fixed
        )
        if self.fault == "capture_mask":
            region.masked.blocked.logical_not_()
        if self.fault == "qsa_capture":
            self.released += 1
            raise RuntimeError("QSA capture failed")

        def replay():
            frame = self.adapter.frame
            op = region.masked
            assert torch.isnan(region.gated).all() and torch.isnan(op.out).all()
            assert torch.equal(region.inputs[0], frame.gate) and region.inputs[0] is not frame.gate
            for t, src in zip(joined._sources(op), joined._sources(frame.control), strict=True):
                assert t.data_ptr() != src.data_ptr() and torch.equal(t, src)
            assert (
                not op.k[self.context_length :].count_nonzero() and not op.v[self.context_length :].count_nonzero()
            )
            assert op.blocked[:, self.context_length :].all()
            if region.n == 2:
                assert op.blocked[0, self.context_length - 1] and not op.blocked[1, self.context_length - 1]
            assert self.events_qsa[-5:] == ["wait", "index", "write", "read", "save"]
            assert all(a is b for a, b in zip(fixed, region._storage(), strict=True))
            region.outputs[0].copy_(region.reduce(region.local_shard()))
            region.scale.copy_(region.weight)
            assert self.rig.lib._combine(region.n * 4, *pointers, 95) == 0
            self.replayed.append((region.index, region.n, self.context_length))
            if self.fault == "stale":
                op.k[-1].add_(1)
            if self.fault == "mask":
                op.blocked.logical_not_()
            if self.fault == "gate":
                region.inputs[0].add_(1)
            if self.fault == "core":
                op.out.add_(1)
            if self.fault == "gated":
                region.gated.add_(1)
            if self.fault == "rebind":
                op.q = op.q.clone()
            if self.fault == "post":
                region.outputs[2].zero_()

        try:
            yield replay
        finally:
            self.released += 1
            assert self.events == ["open"]

    def generate(self, prompt, seq=1):
        # Same logical prefix, different physical addresses across TP ranks.
        self.page = 1 + (seq + self.tp.rank_in_group) % 2
        self.slots = ((2, 5) if seq % 2 else (3, 6))[: 1 + int(self.mtp)]
        schedule = [(prompt, prompt), (1, prompt + 1), (1, prompt + 2)]
        if self.mtp:
            # Reject the first candidate; next step overwrites that physical row.
            # The second candidate is accepted, but output length trims it.
            schedule = [(prompt, prompt), (2, prompt + 2), (2, prompt + 3), (1, prompt + 4)]
        previous = None
        for pos, (n, length) in enumerate(schedule):
            self.resume = 2 if self.mtp and pos == 3 else 1
            self.seed = 99 * seq + pos
            self.context_length = length
            result = self.step(n, self.seed)
            if pos == 1 and self.mtp:
                previous = self.qsites[3].kv_cache[1][self.page, prompt + 1].clone()
            if pos == 2 and self.mtp:
                assert not torch.equal(previous, self.qsites[3].kv_cache[1][self.page, prompt + 1])
            if self.mtp and pos < 3:
                self.step(n, self.seed + 10, draft=True)
            owner, snapshot = self.last
            assert torch.equal(owner.slab.view(torch.int16), snapshot)
            assert self.adapter.frame is None
        return self.worker.fast_stats_910a(), result

    def validate(self, replies, prompt, previous=None):
        return fast.validate_reports(
            replies,
            self.tp.world_size,
            self.cfg,
            True,
            previous,
            prompt_rows=prompt,
            output_rows=3,
            metrics=METRICS if self.mtp else None,
        )

    def close(self):
        super().close()
        assert self.adapter.closed and self.adapter.frame is self.check.qsa is None
        for owner in self.qsites.values():
            assert "_project_qkv_gate" not in vars(owner) and "forward" not in vars(owner.impl)


class Plain(_Exercise, Lab):
    pass


class Combined(_Exercise, FixedLab):
    pass


@pytest.mark.parametrize(
    "size,mtp,full", [(4, False, False), (8, False, False), (8, True, False), (8, False, True), (8, True, True)]
)
def test_decode_graph_absorbs_dense_qsa_and_gate(monkeypatch, tmp_path, size, mtp, full):
    with ExitStack() as stack, torch.inference_mode():
        cls = Combined if full else Plain
        lab = cls(monkeypatch, stack, tmp_path, size=size, mtp=mtp)
        lab.start()
        prior = None
        for seq, prompt in enumerate((3, 16, 3), 1):
            (_, report), _ = lab.generate(prompt, seq)
            row = report[QSA]
            assert row["calls"] == row["verify_calls"] == len(lab.replayed) == seq * (32 if mtp else 20)
            assert row["rows"] == seq * (54 if mtp else 20)
            assert row["graphs"] == (21 if mtp else 10) and row["prefills"] == seq * (10 + mtp)
            assert report[KEY]["graphs"] == (81 if mtp else 40)
            assert report[KEY]["qsa_calls"] == row["calls"]
            assert row["max_abs"] < 0.002
            if full:
                assert report["ri_fused_gdn_tail"]["second_column"] == 30 * seq * mtp
                assert len(lab.check.graphs) == row["graphs"] and len(lab.check.tail.graphs) == 30 * (1 + mtp)
                assert len(lab.grids) == 40 + mtp
                bad = [(rank, deepcopy(report)) for rank in range(size)]
                for _, r in bad:
                    r["ri_fused_gdn_tail"]["second_column"] += 30
                with pytest.raises(RuntimeError, match="recovery count"):
                    lab.validate(bad, prompt, prior)
            replies = [(rank, deepcopy(report)) for rank in range(size)]
            replies[-1][1][QSA]["max_abs"] += 1e-6
            current = lab.validate(replies, prompt, prior)
            for field in row.keys() - {"steps", "max_abs"}:
                bad = deepcopy(replies)
                for _, r in bad:
                    r[QSA][field] += 1
                with pytest.raises(RuntimeError):
                    lab.validate(bad, prompt, prior)
            for fault in ("stale", "rollback", "error", "missing"):
                bad = deepcopy(replies)
                if fault == "error":
                    bad[-1][1][QSA]["max_abs"] = float("nan")
                elif fault == "missing":
                    del bad[-1][1][QSA]
                elif fault == "rollback" and mtp:
                    for _, r in bad:
                        for i in (4, 5):
                            r[QSA]["steps"][i][2] += 1
                else:
                    bad[-1][1][QSA]["steps"][0][2] += 1
                with pytest.raises(RuntimeError):
                    lab.validate(bad, prompt, prior)
            prior = current
        assert len(lab.events_qsa) == 5 * (lab.adapter.calls + lab.adapter.prompts)
        lab.close()


def _first_qsa(lab, n=1):
    # Exercise only the first QSA boundary without involving another
    # projection or expert collective in the fault cases.
    block = lab.blocks.layers[3]
    owner = block.self_attn
    hidden = torch.zeros(n, 8192, dtype=torch.float16)
    injection = torch.zeros(n, 4, dtype=torch.float16)
    lab.check.pending = 3, lab.ctx, hidden, injection
    lab.adapter.last_target = 3, 3
    lab.context_length = 3 + n
    for cache in owner.kv_cache:
        cache[lab.page, :3].fill_(0.25)
    gated = owner.inputs(hidden)
    projected, _ = owner.o_proj.forward(gated)
    region = lab.check.ready[-1]
    if lab.fault == "post_gate":
        region.gated[0, 0] += 1
    if lab.fault == "post_hc":
        region.outputs[1][0, 0] += 1
    return lab.check.consume(hidden, projected, injection, region.weight, *region.layout[1:])


@pytest.mark.parametrize(
    "fault",
    [
        "slot",
        "current",
        "query",
        "hole",
        "sparse",
        "oracle",
        "logits",
        "ungated",
        "capture_mask",
        "qsa_capture",
        "stale",
        "mask",
        "gate",
        "core",
        "gated",
        "rebind",
        "post",
        "post_gate",
        "post_hc",
    ],
)
def test_failures_never_reach_the_expert_mixer(monkeypatch, tmp_path, fault):
    with ExitStack() as stack, torch.inference_mode():
        lab = Plain(monkeypatch, stack, tmp_path)
        lab.start()
        lab.fault = fault
        with pytest.raises(RuntimeError, match="Attention bridge"):
            _first_qsa(lab, 2)
        assert not lab.adapter.calls and not lab.check.handoffs and lab.check.closed
        assert lab.adapter.frame is None and lab.adapter.closed
        if fault in ("slot", "current", "query", "hole", "sparse", "oracle", "logits", "ungated"):
            assert not lab.upstream_calls and not lab.private_calls
        elif fault in ("capture_mask", "qsa_capture"):
            assert lab.upstream_calls == 1 and lab.private_calls == 2
        else:
            assert lab.upstream_calls == 1 and lab.private_calls == 3
        with pytest.raises(RuntimeError, match="incomplete"):
            lab.adapter.stats()
        lab.close()


def test_checked_only_configuration_and_rollback_on_install(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = Plain(monkeypatch, stack, tmp_path)
        assert lab.cfg.keys() == {QSA, KEY, "ri_fused_bridge"}
        for key, value in dict(
            ri_join_attention=False,
            check_fast=False,
            time_ri_joined=True,
            ri_fused_bridge=None,
            ri_qsa=True,
            ri_gdn=True,
            ri_projection=True,
            tbe_fa=str(tmp_path),
            ri_tbe_fa=str(tmp_path),
            max_tokens=17,
            interleave_ids=[1, 2],
            pd_role="consumer",
        ).items():
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(lab.args), **{key: value})))
        for cfg in ({QSA: True}, dict(lab.cfg, ri_join_qsa=1), dict(lab.cfg, ri_qsa=True)):
            with pytest.raises(ValueError):
                lab.worker.install_fast_910a(cfg, True)
        assert not lab.events
        owner = lab.qsites[40].impl
        owner.forward = saved = object()
        with pytest.raises(RuntimeError, match="existing QSA override"):
            lab.start()
        assert lab.hc._hook is lab.qsa._dense_attention is None
        assert owner.forward is saved and lab.events == ["open", "close"]
        for index, site in lab.qsites.items():
            assert "_project_qkv_gate" not in vars(site) and "forward" not in vars(site.o_proj)
            assert ("forward" in vars(site.impl)) == (index == 40)


def test_visible_prefix_rejects_wrong_gdn_recovery_before_projection(monkeypatch, tmp_path):
    with ExitStack() as stack, torch.inference_mode():
        lab = Combined(monkeypatch, stack, tmp_path)
        lab.start()
        lab.slots = (2, 5)
        for seed, (n, length) in enumerate(((3, 3), (2, 5))):
            lab.context_length = length
            lab.step(n, seed)
            lab.step(n, seed + 20, draft=True)
        # Prefix 6 after 5 with two new queries means row 5 was rejected,
        # so all three GDN layers should have recovered column zero.
        lab.resume = 2
        lab.context_length = 6
        before = lab.adapter.calls
        with pytest.raises(RuntimeError, match="GDN recovery differs"):
            lab.step(2, 3)
        assert lab.adapter.calls == before and lab.check.closed
        lab.close()
