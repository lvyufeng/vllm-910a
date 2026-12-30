# SPDX-License-Identifier: Apache-2.0
"""Checked short QSA, sigmoid gate, output projection, TP sum and native HC in one RI.

Keep the indexer, KV update, transfer window, output gate and ordinary TP
projection as the live controls. No cache, context or input-batch address is
an operand of the recording. Only one/two-row decode uses the enlarged graph.
"""

import math
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_attention_bridge_910a as attention, ri_qsa_910a as dense
else:
    import ri_attention_bridge_910a as attention
    import ri_qsa_910a as dense


_KEY = "ri_join_qsa"
_TARGET = tuple(range(3, 40, 4))
_equal = attention._bitwise_equal
_signature = attention._signature


def _require(ok, reason):
    if not ok:
        raise RuntimeError(f"Joined QSA: {reason}")


def _copy(t):
    return t.detach().to("cpu", copy=True)


def _sources(masked):
    return masked.q, masked.k, masked.v, masked.blocked


def _audit(values, expected):
    for value, saved in zip(values, expected, strict=True):
        _require(_equal(value, saved), "changed prefix, mask, gate or result")


class _Region(attention._Region):
    def __init__(self, adapter, index, layer, mixer, x):
        super().__init__(adapter.join, layer, mixer, x)
        self.adapter, self.index = adapter, index
        frame = adapter.frame
        self.masked = dense._Attention(adapter.qsa, frame.control.q, adapter.heads // 2, frame.tree, 128)
        self.gated = torch.empty_like(self.inputs[0])
        self.owned = self._storage()
        self.layout_qsa = tuple(map(_signature, self.owned))
        _require(len({t.data_ptr() for t in self.owned}) == len(self.owned), "aliased recording storage")
        if self.device.type == "npu":
            import torch_npu

            _require(all(torch_npu.get_npu_format(t) in (0, 2) for t in self.owned), "non-base QSA format")

    def _storage(self):
        return (*_sources(self.masked), self.masked.out, self.inputs[0], self.gated, *self.buffers())

    def guard(self):
        super().guard()
        current = self._storage()
        _require(
            self.layout_qsa == tuple(map(_signature, current))
            and all(a is b for a, b in zip(current, self.owned, strict=True))
            and self.adapter.join.qsa is self.adapter
            and self.adapter.owners[self.index].o_proj is self.layer,
            "changed graph or QSA storage",
        )

    def stage(self, mixer, x, hidden, injection):
        # The inherited first input holds raw gate logits, NOT the caller's
        # gated activation. The projection cannot read a precomputed answer.
        frame = self.adapter.frame
        _require(frame.index == self.index and frame.n == self.n, "wrong QSA recording")
        super().stage(mixer, frame.gate, hidden, injection)
        for dst, src in zip(_sources(self.masked), _sources(frame.control), strict=True):
            dst.copy_(src)
        frame.expected = tuple(map(_copy, (*_sources(frame.control), frame.gate, frame.control.out, x)))
        self.poison()

    def poison(self):
        _audit((*_sources(self.masked), self.inputs[0]), self.adapter.frame.expected[:5])
        self.masked.out.fill_(float("nan"))
        self.gated.fill_(float("nan"))
        super().poison()

    def local_shard(self):
        self.masked.compute()
        self.gated.copy_(self.masked.out.flatten(1) * torch.sigmoid(self.inputs[0]))
        return F.linear(self.gated, self.projection)

    def check_core(self):
        _audit((*_sources(self.masked), self.inputs[0], self.masked.out, self.gated), self.adapter.frame.expected)

    def compare(self, x, hidden, injection, output, bias):
        self.check_core()
        frame = self.adapter.frame
        _require(_equal(x, self.gated), "changed gated input at projection")
        expected = self.expected(frame.gate, hidden, injection, output, bias)
        self.audit(expected)
        frame.hc = tuple(map(_copy, expected))
        self.adapter.checked += 1


def _valid(layer, heads, draft):
    return (
        (layer.num_heads, layer.num_kv_heads, layer.head_dim) == (heads, heads // 2, 256)
        and layer.attn_output_gate
        and not layer.use_fused_qsa_prepare
        and not layer.fuse_indexer_projection
        and layer._910a_fixed_qk is (heads == 2 and not draft)
        and not layer.indexer.skip_topk
        and layer.indexer.token_topk >= 128
        and layer.impl.scale == 1 / 16
        and getattr(layer, "hisparse_cache", None) is None
        and all(getattr(layer, name, None) is None for name in ("q_rot", "k_rot", "v_rot", "o_rot"))
    )


class JoinedQsa:
    """A transient pre-gate control. All recordings belong to AttentionBridge."""

    def __init__(self, join, qsa):
        self.join, self.qsa = join, qsa
        self.heads = 16 // join.tp
        self.owners = {i: b.self_attn for i, (b, _, draft) in enumerate(join.sites) if i in _TARGET or draft}
        self.hooks = {}
        self.frame = None
        self.gdn = {}
        self.last_target = None
        self.request = self.next_target = self.checked = self.calls = self.rows = self.prompts = 0
        self.steps = []
        self.max_abs = 0.0
        self.closed = False

    def install(self, stack):
        _require(
            self.join.qsa is None
            and self.join.warm is None
            and not self.join.graphs
            and self.qsa._dense_attention is None
            and self.join.parent.verify,
            "conflicting attention hook",
        )
        _require(len({id(a.impl) for a in self.owners.values()}) == len(self.owners), "shared QSA implementation")
        self.join.qsa = self
        stack.callback(self.close)
        for index, layer in self.owners.items():
            _require(
                _valid(layer, self.heads, index == 40) and layer.o_proj is self.join.sites[index][1],
                "unsupported QSA site",
            )
            self.hooks[index] = []
            for owner, name, func in (
                (layer, "_project_qkv_gate", self.prepare),
                (layer.impl, "forward", self.attend),
            ):
                _require(name not in vars(owner), "existing QSA override")
                hook = partial(func, index, getattr(owner, name))
                setattr(owner, name, hook)
                stack.callback(delattr, owner, name)
                self.hooks[index].append((owner, name, hook))

    def _bound(self, index):
        layer = self.owners[index]
        return self.hooks[index][1][0] is layer.impl and all(
            getattr(obj, name) is fn for obj, name, fn in self.hooks[index]
        )

    def guard(self, index):
        join = self.join
        layer = self.owners[index]
        _require(
            not self.closed
            and join.qsa is self
            and join.warm is None
            and self.qsa._dense_attention is None
            and join.pending is not None
            and join.pending[0] == index
            and join.pending[1] is join.parent.context()
            and join.ready is None
            and join.sites[index][0].self_attn is layer
            and layer.o_proj is join.sites[index][1]
            and self._bound(index)
            and _valid(layer, self.heads, index == 40),
            "wrong QSA owner, mode or context",
        )

    def prepare(self, index, original, *args, **kwargs):
        result = None

        def run():
            nonlocal result
            self.guard(index)
            _require(self.frame is None and not torch.npu.is_current_stream_capturing(), "nested QSA invocation")
            result = original(*args, **kwargs)
            q, k, v, gate = result
            n = len(self.join.pending[2])
            _require(
                1 <= n <= 16
                and q.shape == gate.shape == (n, self.heads * 256)
                and k.shape == v.shape == (n, self.heads * 128)
                and all(t.dtype == torch.float16 and t.device == self.join.pending[2].device for t in result),
                "invalid post-RoPE tensors or gate logits",
            )
            # The gate can be a view into the packed projection. Snapshot it
            # before the indexer runs, not after the upstream multiplication.
            self.frame = SimpleNamespace(
                index=index,
                n=n,
                q=q,
                k=k,
                v=v,
                gate=gate.clone(memory_format=torch.contiguous_format),
                control=None,
                span=None,
                hc=None,
            )
            return index, n

        self.join._check("QSA logits", run)
        return result

    def gdn_step(self, index, n, offset):
        # Each group of three GDN layers precedes its own QSA site. Keep
        # only logical evidence: the allocator can remap pages independently.
        expected = _TARGET[self.next_target] - 3 + len(self.gdn)
        _require(index == expected and len(self.gdn) < 3, "out-of-order GDN site")
        self.gdn[index] = n, offset

    def _target(self, index, span):
        _, n, length, _ = span
        _require(
            index == _TARGET[self.next_target] and (not self.next_target or self.steps[-1] == span),
            "different target site or visible prefix",
        )
        # Only the first QSA site advances logical history. The remaining
        # nine must confirm their three GDN layers used the same recovery.
        if not self.next_target:
            if self.last_target is None:
                _require(n == length and n >= 3, "expected unchunked target prompt")
                self.offset = 0
            else:
                prev_n, prev_length = self.last_target
                rollback = prev_length + n - length
                _require(n <= 2 and 0 <= rollback <= int(prev_n == 2), "invalid prefix after rollback")
                self.offset = int(prev_n == 2) - rollback
            self.last_target = n, length
        if hasattr(self.join, "tail") and n <= 2:
            _require(
                self.gdn == dict.fromkeys(range(index - 3, index), (n, self.offset)),
                "GDN recovery differs from visible prefix",
            )
        else:
            _require(not self.gdn, "unexpected GDN recovery")
        self.gdn.clear()

    def attend(self, index, original, layer, query, kv_cache, attn_metadata, output, **kwargs):
        # Called by the original impl inside attention_transfer_window, after
        # the page write. No private TP collective is submitted in this phase.
        def run():
            self.guard(index)
            frame = self.frame
            n = attn_metadata.num_actual_tokens
            (length,) = kwargs["seq_lens"].tolist()
            pos = kwargs["logical_positions"][:n].tolist()
            _require(
                layer is self.owners[index]
                and index == frame.index
                and frame.span is None
                and kv_cache is layer.kv_cache
                and kwargs.get("dcp_topk") is None
                and type(n) is int
                and n == frame.n
                and type(length) is int
                and n <= length <= 128
                and query.shape == output.shape == (n, self.heads, 256)
                and _signature(query) == _signature(frame.q.view_as(query))
                and output.dtype == query.dtype
                and output.device == query.device
                and kwargs["token_to_req"][:n].tolist() == [0] * n
                and pos == list(range(length - n, length)),
                "unexpected QSA metadata or active rows",
            )
            draft = index == 40
            frame.tree = layer._910a_fixed_qk
            span = [int(draft), n, length, int(frame.tree)]
            if draft:
                _require(
                    not self.next_target and self.steps and self.steps[-1][:3] == [0, n, length],
                    "draft span differs from target",
                )
            else:
                self._target(index, span)
            if draft or not self.next_target:
                _require(len(self.steps) < 64, "excessive worker steps")
                self.steps.append(span)
            if not draft:
                self.next_target = (self.next_target + 1) % len(_TARGET)
            frame.span = span
            prefix = self._prefix(frame, kv_cache, attn_metadata, pos, length)
            result = original(layer, query, kv_cache, attn_metadata, output, **kwargs)
            _require(result is output and torch.isfinite(output.cpu()).all(), "invalid paged reference")
            if n <= 2:
                control = dense._Attention(self.qsa, query, self.heads // 2, frame.tree, 128)
                control.stage(query, *prefix, [p + 1 for p in pos])
                control.out.fill_(float("nan"))
                control.compute()
                expected, actual = output.cpu().float(), control.out.cpu().float()
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
                self.max_abs = max(self.max_abs, (actual - expected).abs().max().item())
                frame.control = control
                # Feed the exact fixed-width result to the ORIGINAL gate and
                # projection so the subsequent same-input checks are bitwise.
                output.copy_(control.out)
            frame.pre_gate = output
            frame.q = frame.k = frame.v = None
            return index, span

        self.join._check("QSA prefix", run)
        return output

    def _prefix(self, frame, kv_cache, md, pos, length):
        k, v = kv_cache[:2]
        _require(
            k.ndim == 4
            and k.shape == v.shape
            and k.dtype == v.dtype == torch.float16
            and k.device == v.device == frame.q.device,
            "unexpected page pool",
        )
        if k.shape[2] == 128:
            k, v = k.transpose(1, 2), v.transpose(1, 2)
        _require(k.shape[1:] == (128, self.heads // 2, 256), "unexpected QSA page layout")
        table = md.block_table[0].cpu().long()
        page = int(table[0])
        _require(
            md.slot_mapping.reshape(-1)[: frame.n].tolist() == [128 * page + p for p in pos],
            "write slots differ from the visible prefix",
        )
        keys, values = (self.qsa._prefix(cache, table, length) for cache in (k, v))
        _require(
            _equal(keys[-frame.n :].flatten(1), frame.k) and _equal(values[-frame.n :].flatten(1), frame.v),
            "current KV differs from the written rows",
        )
        return keys, values

    def check_gate(self, index, x):
        self.guard(index)
        frame = self.frame
        _require(frame.index == index and frame.span is not None and frame.n == len(x), "missing QSA result")
        value = frame.control.out if frame.n <= 2 else frame.pre_gate
        _require(
            _equal(value, frame.pre_gate)
            and _equal(value.flatten(1) * torch.sigmoid(frame.gate), x)
            and torch.isfinite(x.cpu()).all(),
            "changed upstream attention or gate",
        )
        if frame.n > 2:
            self.prompts += 1
            self.frame = None
        return frame.span

    def region(self, index, layer, mixer, x):
        return _Region(self, index, layer, mixer, x)

    def check_consumer(self, index, region):
        frame = self.frame
        _require(
            frame.index == index == region.index
            and self._bound(index)
            and self.join.graphs[index, frame.n][0] is region
            and frame.hc is not None,
            "missing or stale QSA consumer",
        )
        region.check_core()
        region.audit(frame.hc)

    def finish(self):
        self.calls += 1
        self.rows += self.frame.n
        self.frame = None

    def stats(self):
        join = self.join
        _require(
            not self.closed
            and not join.closed
            and join.qsa is self
            and self.frame is None
            and not self.gdn
            and self.steps
            and self.next_target == 0
            and self.calls == self.checked
            and all(self._bound(index) for index in self.owners)
            and self.qsa._dense_attention is None,
            "incomplete QSA handoff",
        )
        keys = [(i, n) for (i, n), (r, _) in join.graphs.items() if isinstance(r, _Region)]
        _require(
            set(keys) == {key for key in join.counts if key[0] in self.owners}
            and self.calls == sum(join.counts[key] for key in keys)
            and self.rows == sum(join.counts[i, n] * n for i, n in keys),
            "incomplete joined graph coverage",
        )
        self.request += 1
        self.last_target = None
        steps, self.steps = self.steps, []
        return dict(
            request=self.request,
            steps=steps,
            calls=self.calls,
            rows=self.rows,
            verify_calls=self.checked,
            sites=len(self.owners),
            graphs=len(keys),
            prefills=self.prompts,
            max_abs=self.max_abs,
        )

    def close(self):
        self.closed = True
        self.join.qsa = self.frame = None
        self.gdn.clear()
        self.hooks.clear()


def attach(stack, join):
    with ExitStack() as scope:
        try:
            from vllm_ascend.models.qwen4_exp import qsa_910a

            adapter = JoinedQsa(join, qsa_910a)
            adapter.install(scope)
        except Exception:
            join.parent.agree(["QSA install"])
            raise
        _require(not join.parent.agree([]), "a peer rejected installation")
        stack.enter_context(scope.pop_all())
        return adapter


def validate(reports, previous, tp, draft, prompt, output, metrics):
    _require(
        tp in (4, 8)
        and (not draft or tp == 8)
        and type(prompt) is int
        and 3 <= prompt <= 16
        and type(output) is int
        and 2 <= output <= 16
        and (previous is None or previous.keys() == reports.keys()),
        "invalid request",
    )
    first = reports[0][_KEY]
    _require(isinstance(first, dict), "missing report")
    steps = first.get("steps")
    targets, proposals = dense.check_schedule(steps, 16 // tp, draft, prompt, output, metrics, require=_require)
    _require(not draft or len(proposals) >= 2, "missing draft decode")
    # A successor reuses column 1 iff both rows of the preceding pair survived.
    contexts = [s[2] for s in steps if not s[0]]
    second = sum(
        targets[i - 1] == 2 and contexts[i] == contexts[i - 1] + targets[i] for i in range(1, len(targets))
    )
    for rank, report in reports.items():
        row, bridge = report[_KEY], report["ri_join_attention"]
        if "ri_fused_gdn_tail" in report:
            old = previous[rank]["ri_fused_gdn_tail"]["second_column"] if previous else 0
            _require(
                report["ri_fused_gdn_tail"].get("second_column") == old + 30 * second,
                "GDN recovery count differs from QSA",
            )
        prior = previous[rank][_KEY] if previous else {}
        before = previous[rank]["ri_join_attention"] if previous else {}
        _require(isinstance(row, dict) and isinstance(bridge, dict), "missing rank evidence")
        calls = prior.get("calls", 0) + 10 * (len(targets) - 1) + len(proposals[1:])
        rows = prior.get("rows", 0) + 10 * sum(targets[1:]) + sum(proposals[1:])
        dc = before.get("draft_calls", 0) + len(proposals[1:])
        dr = before.get("draft_rows", 0) + sum(proposals[1:])
        _require(
            bridge.get("qsa_calls") == calls
            and bridge.get("draft_calls") == dc
            and bridge.get("draft_rows") == dr
            and bridge.get("rows") == 4 * (rows - dr) + dr,
            "QSA and attention counts differ",
        )
        graphs = 10 * (1 + int(calls - dc < rows - dr < 2 * (calls - dc)))
        if draft:
            graphs += 1 + int(dc < dr < 2 * dc)
        expected = dict(
            request=prior.get("request", 0) + 1,
            calls=calls,
            verify_calls=calls,
            rows=rows,
            sites=10 + draft,
            graphs=graphs,
            prefills=prior.get("prefills", 0) + 10 + draft,
        )
        _require(
            row.keys() == expected.keys() | {"steps", "max_abs"}
            and all(type(row[k]) is int and row[k] == v for k, v in expected.items())
            and row["steps"] == steps
            and all(type(x) is int for step in row["steps"] for x in step)
            and type(row["max_abs"]) in (float, int)
            and math.isfinite(row["max_abs"])
            and row["max_abs"] >= prior.get("max_abs", 0),
            "invalid counters or rank disagreement",
        )
