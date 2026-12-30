# SPDX-License-Identifier: Apache-2.0
"""Fixed-width causal attention for the single-request offline 910A probe.

This is a consumer of already-written upstream pages. It does not suppress the
indexer, KV update, distributed reduction, or layer-transfer callbacks. Only a
dense short prefix is eligible. An explicit sparse selection stays with vLLM.
"""

import math
from contextlib import ExitStack

import torch

if __package__:
    from .ri_decode_910a import _record, _StreamBound
else:
    from ri_decode_910a import _record, _StreamBound


def check_schedule(steps, heads, draft, prompt, output, metrics, *, require):
    """The next target prefix tells whether the prior verification rolled back."""
    require(isinstance(steps, list) and 2 <= len(steps) <= 64, "incomplete schedule")
    target, proposal, contexts = [], [], []
    for i, span in enumerate(steps):
        require(isinstance(span, list) and len(span) == 4 and all(type(v) is int for v in span), "bad step")
        role, n, context, tree = span
        rows = proposal if role else target
        require(
            0 <= role <= draft
            and (not role or (i and steps[i - 1][:3] == [0, n, context]))
            and n <= context <= 128
            and tree == int(not role and heads == 2)
            and ((n == context == prompt) if not rows else 1 <= n <= 1 + draft),
            "wrong site or rows",
        )
        if not role:
            if target:
                require(n == 1 or steps[i - 1][0] == 1, "verification without draft")
                rollback = contexts[-1] + n - context
                require(0 <= rollback <= int(target[-1] == 2), "invalid target prefix after rollback")
            contexts.append(context)
        rows.append(n)
    if draft:
        require(
            isinstance(metrics, dict)
            and metrics.keys() == {"draft_tokens", "verified_tokens", "accepted_tokens", "rejected_tokens"}
            and all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0 and x == int(x) for x in metrics.values()
            ),
            "missing MTP metrics",
        )
        # The scheduler may trim the last pair or allow physical run-ahead.
        # Count only steps contributing to the visible answer, as for GDN.
        generated, verified, accepted = 1, 0, 0
        for i, n in enumerate(target[1:], 1):
            if generated >= output:
                break
            if i + 1 < len(target):
                take = n - 1 - (contexts[i] + target[i + 1] - contexts[i + 1])
            else:
                take = metrics["accepted_tokens"] - accepted
            require(0 <= take < n, "impossible acceptance")
            accepted += take
            verified += n - 1
            generated += 1 + take
        require(
            0 < verified <= metrics["draft_tokens"] <= len(proposal)
            and metrics["verified_tokens"] == verified
            and metrics["accepted_tokens"] == accepted
            and verified == accepted + metrics["rejected_tokens"]
            and generated >= output,
            "MTP schedule disagrees with QSA",
        )
    else:
        require(metrics is None and len(target) >= output, "incomplete AR execution")
    return target, proposal


class _Attention(_StreamBound):
    def __init__(self, qsa, q, kv_heads, tree, width):
        self.device = q.device
        self.reduce = qsa.fixed_sum_256 if tree else lambda x: x.sum(-1)
        self.q = q.new_empty(q.shape)
        self.k = q.new_empty((width, kv_heads, 256))
        self.v = torch.empty_like(self.k)
        self.blocked = q.new_empty((len(q), width), dtype=torch.bool)
        self.indices = torch.arange(width, device="cpu", dtype=torch.int32)
        self.out = torch.empty_like(self.q)

    def stage(self, q, k, v, counts):
        # Never stage unallocated page 0, adjacent layers, or stale values in
        # the last page. Padding the logits alone cannot neutralize 0 * NaN.
        self.bind_stream()
        self.q.copy_(q)
        self.k.zero_()
        self.v.zero_()
        self.k[: len(k)].copy_(k)
        self.v[: len(v)].copy_(v)
        ends = torch.tensor(counts, dtype=torch.int32, device="cpu")
        self.blocked.copy_(self.indices[None, :] >= ends[:, None])

    def compute(self):
        # The row count is static, the prefix length is not. The last row of
        # a verification pair must never affect the first row's softmax.
        n, h, _ = self.q.shape
        kv = self.k.shape[1]
        query = self.q.float().view(n, 1, kv, h // kv, 256)
        score = self.reduce(query * self.k.float()[None, :, :, None, :]) * (1 / 16)
        score.masked_fill_(self.blocked[:, :, None, None], float("-inf"))
        probs = score.softmax(1)
        values = probs[..., None] * self.v.float()[None, :, :, None, :]
        self.out.copy_(values.sum(1).reshape_as(self.out))


class DenseQsa:
    """Hold private attention inputs until the worker drops all replay graphs."""

    def __init__(self, qsa, verify=False, *, record=_record, kernel=None):
        self.qsa = qsa
        self.verify = verify
        self.kernel = kernel
        self.record = record
        self.stack = ExitStack()
        self.graphs = {}
        self.calls = self.checked = self.rows = self.max_context = self.fallbacks = 0
        self.max_error = 0.0
        self.closed = False

    def __call__(self, q, k, v, table, reqs, pos, lens, scale, out, n, tree):
        if self.closed:
            raise RuntimeError("Closed QSA execution context")
        if (
            not 1 <= n <= 16
            or q.ndim != 3
            or q.shape != out.shape
            or len(q) < n
            or q.shape[1:] not in ((2, 256), (4, 256))
            or k.ndim != 4
            or v.shape != k.shape
            or k.shape[2:] not in ((1, 256), (2, 256))
            or q.shape[1] % k.shape[2]
            or scale != 1 / 16
            or len(lens) != 1
            or not 1 <= lens[0] <= 128
            or reqs[:n] != [0] * n
            or len(pos) < n
            or any(p < 0 for p in pos[:n])
            or any(t.dtype != torch.float16 or t.device != q.device for t in (q, k, v, out))
        ):
            self.fallbacks += 1
            return None
        counts = [min(p + 1, lens[0]) for p in pos[:n]]
        current = max(counts)
        keys = self.qsa._prefix(k, table[0], current)
        values = self.qsa._prefix(v, table[0], current)
        label = (n, q.shape[1], k.shape[2], tree, q.device)
        first = label not in self.graphs
        if first:
            region = _Attention(self.qsa, q[:n], k.shape[2], tree, 512 if self.kernel else 128)
            if self.kernel:
                execute = None
            else:
                region.stage(q[:n], keys, values, counts)
                execute = self.stack.enter_context(self.record(region))
        else:
            region, execute = self.graphs[label]
        region.stage(q[:n], keys, values, counts)
        if self.kernel:
            result = self.kernel(region.q, region.k, region.v, region.blocked, scale)
        else:
            if first or self.verify:
                region.out.fill_(float("nan"))
            execute()
            result = region.out
        if first or self.verify:
            ref = self.qsa._attend_eager(q, k, v, table, reqs, pos, lens, scale, torch.empty_like(out), n, tree)
            expected = ref[:n].cpu().float()
            actual = result.cpu().float()
            if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
                raise RuntimeError("Non-finite QSA result")
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
            self.max_error = max(self.max_error, (actual - expected).abs().max().item())
            self.checked += 1
        if first:
            self.graphs[label] = region, execute
        out.zero_()
        out[:n].copy_(result)
        self.calls += 1
        self.rows += n
        self.max_context = max(self.max_context, current)
        return out

    def stats(self):
        return dict(
            calls=self.calls,
            verify_calls=self.checked,
            max_abs=self.max_error,
            rows=self.rows,
            max_context=self.max_context,
            shapes=len(self.graphs),
            fallbacks=self.fallbacks,
        )

    def close(self):
        self.closed = True
        self.stack.close()
        self.graphs.clear()


def attach(stack, qsa, verify, *, kernel=None):
    if qsa._dense_attention is not None:
        raise RuntimeError("An attention override is already active")
    executor = DenseQsa(qsa, verify, kernel=kernel)
    stack.callback(executor.close)
    qsa._dense_attention = executor
    stack.callback(setattr, qsa, "_dense_attention", None)
    return executor
