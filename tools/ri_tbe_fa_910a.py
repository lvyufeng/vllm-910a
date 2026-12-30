# SPDX-License-Identifier: Apache-2.0
"""One checked 16x512 TBE recording for all short dense QSA sites on a TP rank.

Only the private pack, masked launch and unpack are captured. QSA still owns
index selection, paged K/V loads and stores, connector callbacks and the gate.
"""

import ctypes as ct
import math
import os
import threading
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

if __package__:
    from . import ri_qsa_910a as dense, tbe_fa_910a as fa
    from .ri_decode_910a import _StreamBound, _bitwise_equal, _record
else:
    import ri_qsa_910a as dense
    import tbe_fa_910a as fa
    from ri_decode_910a import _StreamBound, _bitwise_equal, _record


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"Masked FA replay: {message}")


def _layout(t):
    return t.data_ptr(), t.shape, t.stride(), t.dtype, t.device


class _Grid(_StreamBound):
    def __init__(self, kernel):
        self.kernel = kernel
        self.device = kernel.device
        self.ws = fa._Workspace(self.device, kernel.heads)
        self.warm, self.capture = kernel._new_args(), kernel._new_args()
        self.q = self.ws.q_nz.new_empty((fa.FA_NQ, kernel.heads, fa.FA_D))
        self.k = self.q.new_empty((fa.FA_N, kernel.kv_heads, fa.FA_D))
        self.v = torch.empty_like(self.k)
        self.blocked = self.q.new_empty((fa.FA_NQ, fa.FA_N), dtype=torch.bool)
        self.out = torch.empty_like(self.q)
        self.tensors = self.buffers()
        self.fixed = tuple(map(_layout, self.tensors))
        self.commands = self.warm, self.capture, kernel._arg_storage
        self.descriptors = self.addresses()
        self.handle, self.info = kernel._handle, kernel.info
        self.launches = 0
        self.guard()

    def buffers(self):
        return (
            self.q,
            self.k,
            self.v,
            self.blocked,
            self.out,
            *self.ws.buffers(),
            *self.kernel._workspace.buffers(),
        )

    def addresses(self):
        return tuple(ct.addressof(b) for b in (self.warm, self.capture, self.kernel._arg_storage))

    def guard(self):
        api = self.kernel
        self.bind_stream()
        _require(os.environ.get("TASK_QUEUE_ENABLE") == "0", "disable the host queue before starting the worker")
        _require(
            self.handle
            and api._handle == self.handle
            and api.info == self.info
            and api._host.current_device() == api._device_key[1]
            and api._host.current_stream_ptr(self.device) == api._stream
            and not torch.npu.is_current_stream_capturing(),
            "changed execution stream, device or kernel",
        )
        current = self.buffers()
        _require(
            self.addresses() == self.descriptors
            and len(set(self.descriptors)) == 3
            and self.fixed == tuple(map(_layout, current))
            and len({t.data_ptr() for t in current}) == len(current)
            and all(
                t is original
                and t.data_ptr() % 32 == 0
                and t.is_contiguous()
                and api._host.tensor_format(t) in (0, 2)
                for t, original in zip(current, self.tensors, strict=True)
            ),
            "changed or shared recording buffers",
        )

    def compute(self):
        # _record invokes this exactly twice. The descriptor on the persistent
        # stream must never be rewritten by the eager reference or warm-up.
        api = self.kernel
        stream = api._host.current_stream_ptr(self.device)
        capture = getattr(self, "capture_stream", None)
        if self.launches == 0 and capture is None and stream == api._stream:
            command = self.warm
        elif self.launches == 1 and capture is not None and stream == capture.npu_stream != api._stream:
            command = self.capture
        else:
            raise RuntimeError("Unexpected TBE recording stream or duplicate submission")
        self.ws.pack(self.q, self.k, self.v, self.blocked, 1 / 16)
        api._launch(self.ws, command, stream)
        self.out.copy_(fa.unpack_output(self.ws.o_nz, fa.FA_NQ))
        self.launches += 1

    def stage(self, q, k, v, mask):
        self.guard()
        self.q.zero_()
        self.q[: len(q)].copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)
        self.blocked.fill_(True)
        self.blocked[: len(q)].copy_(mask)

    def poison(self):
        for t in (*self.ws.buffers(), self.out):
            t.fill_(float("nan"))

    def check(self, n, expected, lse):
        self.guard()
        reference = self.kernel._workspace
        for got, want in zip(self.ws.buffers()[:4], reference.buffers()[:4], strict=True):
            _require(_bitwise_equal(got, want), "different packed query, KV or causal mask")
        result = self.out[:n]
        normalizer = self.ws.l[0, :, :n].cpu()
        _require(
            _bitwise_equal(result, expected)
            and _bitwise_equal(fa.unpack_output(self.ws.o_nz, n), expected)
            and _bitwise_equal(normalizer, reference.l[0, :, :n])
            and torch.isfinite(expected.cpu()).all()
            and torch.isfinite(normalizer).all(),
            "missing or unequal output or LSE",
        )
        error = (normalizer - lse).abs().max().item()
        _require(error < 5e-3, "invalid log-sum-exp")
        return result, error


class Replay:
    """Checked kernel for DenseQsa. Its original live-page oracle still runs."""

    def __init__(self, kernel, record):
        self.grid = _Grid(kernel)
        self.record = record
        self.stack = ExitStack()
        self.execute = None
        self.calls = 0
        self.max_lse_abs = 0.0
        self.closed = False
        self.lock = threading.Lock()

    def __call__(self, q, k, v, mask, scale):
        _require(self.lock.acquire(blocking=False), "concurrent or recursive invocation")
        try:
            return self._run(q, k, v, mask, scale)
        finally:
            self.lock.release()

    def _run(self, q, k, v, mask, scale):
        _require(not self.closed and scale == 1 / 16, "inactive grid or unexpected QK scale")
        grid = self.grid
        api = grid.kernel
        grid.guard()
        # Check log-sum-exp independently on the live rows, not on the fully
        # masked padding, whose numerical output is intentionally unspecified.
        blocked = mask.cpu()
        counts = (~blocked).sum(1)
        width = int(counts.max())
        _require(
            1 <= int(counts.min()) <= width <= 128
            and counts.tolist() == list(range(width - len(q) + 1, width + 1))
            and torch.equal(blocked, torch.arange(fa.FA_N, device="cpu")[None, :] >= counts[:, None]),
            "non-causal prefix",
        )
        _require(not k[width:].cpu().count_nonzero() and not v[width:].cpu().count_nonzero(), "nonzero KV padding")
        keys = k[:width].cpu().float().repeat_interleave(2, dim=1).permute(1, 2, 0)
        scores = (q.cpu() * scale).float().transpose(0, 1) @ keys
        lse = torch.logsumexp(scores.masked_fill(blocked[:, :width], -torch.inf), -1)
        # Controls use a separate packed workspace and the original live T.
        api._workspace.o_nz.fill_(float("nan"))
        api._workspace.l.fill_(float("nan"))
        expected = api(q, k, v, mask, scale)
        grid.stage(q, k, v, mask)
        if self.execute is None:
            self.execute = self.stack.enter_context(self.record(grid, before_capture=grid.guard))
            _require(grid.launches == 2, "expected a warm-up and one capture")
            grid.stage(q, k, v, mask)
        grid.poison()
        self.execute()
        result, error = grid.check(len(q), expected, lse)
        self.max_lse_abs = max(self.max_lse_abs, error)
        self.context, self.counts = width, counts.tolist()
        self.calls += 1
        return result

    def close(self):
        self.closed = True
        self.stack.close()
        self.execute = None


def attach(stack, qsa, kernel, *, record=None):
    """The caller owns the eager kernel; destroy recordings before releasing it."""
    replay = Replay(kernel, record or _record)
    stack.callback(replay.close)
    return dense.attach(stack, qsa, True, kernel=replay)


def stats(op):
    replay = op.kernel
    grid = replay.grid
    report = op.stats()
    _require(
        not op.closed
        and not replay.closed
        and replay.execute is not None
        and report["calls"] == report["verify_calls"] == replay.calls > 0
        and not report["fallbacks"]
        and grid.launches == 2,
        "incomplete checks",
    )
    grid.guard()
    return dict(
        report,
        graphs=1,
        replays=replay.calls,
        lse_checks=replay.calls,
        max_lse_abs=replay.max_lse_abs,
        heads=grid.kernel.heads,
        kernel_sha256=grid.info.sha256,
        block_dim=grid.info.block_dim,
    )


def _options(options, size):
    _require(isinstance(options, (tuple, list)) and len(options) == 3, "invalid worker options")
    directory, tp, draft = options
    _require(
        isinstance(directory, str)
        and Path(directory).is_absolute()
        and type(tp) is int
        and tp == size
        and tp in (4, 8)
        and type(draft) is bool
        and (not draft or tp == 8),
        "wrong directory or TP mode",
    )
    return directory, 16 // tp, draft


class _Sites:
    """Bind the locked impl.forward inside the existing KV transfer window."""

    def __init__(self, op, layers, vote):
        self.op, self.layers, self.vote = op, layers, vote
        self.steps = []
        self.next_target = self.draft_calls = self.draft_rows = self.request = 0
        self.failed = False

    def _check(self, phase, fn):
        try:
            _require(not self.failed, "closed worker transaction")
            tag = (phase, self.request, self.op.calls, fn())
        except BaseException:
            self.failed = True
            self.vote(None)
            raise
        if not self.vote(tag):
            self.failed = True
            raise RuntimeError(f"Masked FA replay: peer rejected {phase}")

    def forward(self, index, original, layer, query, kv_cache, attn_metadata, output, **kwargs):
        candidate = span = None
        draft = index == 10

        def run():
            nonlocal candidate, span
            op = self.op
            n = attn_metadata.num_actual_tokens
            _require(
                op.qsa._dense_attention is op
                and self.layers[index] is layer
                and layer.impl.forward is self.wrappers[index]
                and not layer.indexer.skip_topk
                and layer.indexer.token_topk >= 128
                and layer.impl.scale == 1 / 16
                and type(n) is int
                and 1 <= n <= 16
                and query.shape == output.shape
                and query.shape[1:] == (op.kernel.grid.kernel.heads, 256)
                and getattr(layer, "hisparse_cache", None) is None
                and layer._910a_fixed_qk is (not draft and query.shape[1] == 2)
                and kwargs.get("dcp_topk") is None,
                "unexpected dense attention site",
            )
            _require(
                (draft and self.next_target == 0 and self.steps and self.steps[-1][0] == 0)
                or (not draft and index == self.next_target),
                "out-of-order target or draft",
            )
            before = op.calls
            op.kernel.grid.guard()
            candidate = torch.empty_like(output)
            returned = original(layer, query, kv_cache, attn_metadata, candidate, **kwargs)
            _require(
                returned is candidate
                and op.calls == op.checked == op.kernel.calls == before + 1
                and not op.fallbacks
                and _bitwise_equal(candidate[:n], op.kernel.grid.out[:n])
                and not candidate[n:].cpu().count_nonzero(),
                "missing dense replay or changed result",
            )
            span = [int(draft), n, op.kernel.context, int(layer._910a_fixed_qk)]
            if draft:
                _require(self.steps[-1][1:3] == span[1:3], "draft rows differ from target")
            if not draft and index:
                _require(self.steps[-1] == span, "inconsistent target QSA span")
            else:
                _require(len(self.steps) < 64, "excessive worker steps")
            return index, span, op.kernel.counts

        def publish():
            output.copy_(candidate)
            _require(_bitwise_equal(output, candidate), "changed QSA handoff")
            return index

        self._check("site", run)
        self._check("handoff", publish)
        if index in (0, 10):
            self.steps.append(span)
        if draft:
            self.draft_calls += 1
            self.draft_rows += span[1]
        else:
            self.next_target = (index + 1) % 10
        return output

    def stats(self):
        _require(
            not self.failed
            and self.steps
            and not self.next_target
            and self.op.qsa._dense_attention is self.op
            and all(layer.impl.forward is fn for layer, fn in zip(self.layers, self.wrappers, strict=True)),
            "incomplete worker step",
        )
        result = stats(self.op)
        self.request += 1
        result.update(
            request=self.request,
            steps=self.steps,
            draft_calls=self.draft_calls,
            draft_rows=self.draft_rows,
            sites=len(self.layers),
            layouts=sorted([n, int(tree)] for n, _, _, tree, _ in self.op.graphs),
        )
        self.steps = []
        return result


def _bind(scope, runner, options, group, vote):
    from vllm_ascend.models.qwen4_exp import qsa_910a

    directory, heads, draft = _options(options, group.world_size)
    model = runner.get_model().model
    spec = runner.speculator
    _require(len(model.layers) == 40 and draft == (spec is not None), "wrong target or draft")
    indices = [i for i, block in enumerate(model.layers) if getattr(block, "self_attn", None) is not None]
    _require(indices == list(range(3, 40, 4)), "unexpected QSA layer placement")
    layers = [model.layers[i].self_attn for i in indices]
    if draft:
        predictor = spec.model.model
        _require(
            spec.num_speculative_steps == 1
            and len(predictor.layers) == 1
            and getattr(predictor, "_prefill_rows", None) is None,
            "expected full-row k=1",
        )
        layers.append(predictor.layers[0].self_attn)
    _require(len(layers) == len({id(layer.impl) for layer in layers}) == 10 + draft, "missing or shared QSA site")
    device = layers[0].q_norm.weight.device
    for i, layer in enumerate(layers):
        _require(
            (layer.num_heads, layer.num_kv_heads, layer.head_dim) == (heads, heads // 2, 256)
            and layer._910a_fixed_qk is (i < 10 and heads == 2)
            and layer.q_norm.weight.device == device
            and layer.impl.scale == 1 / 16
            and not layer.indexer.skip_topk
            and layer.indexer.token_topk >= 128
            and "forward" not in vars(layer.impl),
            "unsupported QSA owner",
        )
    kernel = fa.MaskedFA(directory, heads, device)
    scope.callback(kernel.close)
    sites = _Sites(attach(scope, qsa_910a, kernel), layers, vote)
    sites.wrappers = []
    for i, layer in enumerate(layers):
        wrapper = partial(sites.forward, i, layer.impl.forward)
        layer.impl.forward = wrapper
        sites.wrappers.append(wrapper)
        scope.callback(delattr, layer.impl, "forward")
    return sites


def install(stack, runner, options):
    from vllm.distributed import get_pp_group, get_tp_group

    tp = get_tp_group()
    _require(tp.cpu_group is not None and get_pp_group().world_size == 1, "missing TP control group")

    def vote(tag):
        gathered = [None] * tp.world_size
        torch.distributed.all_gather_object(gathered, tag, group=tp.cpu_group)
        return tag is not None and all(t == tag for t in gathered)

    with ExitStack() as scope:
        try:
            sites = _bind(scope, runner, options, tp, vote)
            info = sites.op.kernel.grid.info
            tag = ("tbe", len(sites.layers), info.sha256, info.kernel_name, info.block_dim)
        except BaseException:
            vote(None)
            raise
        _require(vote(tag), "peer rejected installation or different kernel")
        stack.enter_context(scope.pop_all())
        return sites


def _schedule(steps, heads, draft, prompt, output, metrics):
    """The next target prefix tells whether the prior verification rolled back."""
    _require(isinstance(steps, list) and 2 <= len(steps) <= 64, "incomplete schedule")
    target, proposal, contexts = [], [], []
    for i, span in enumerate(steps):
        _require(isinstance(span, list) and len(span) == 4 and all(type(v) is int for v in span), "bad step")
        role, n, context, tree = span
        rows = proposal if role else target
        _require(
            0 <= role <= draft
            and (not role or (i and steps[i - 1][:3] == [0, n, context]))
            and n <= context <= 128
            and tree == int(not role and heads == 2)
            and ((n == context == prompt) if not rows else 1 <= n <= 1 + draft),
            "wrong site or rows",
        )
        if not role:
            if target:
                _require(n == 1 or steps[i - 1][0] == 1, "verification without draft")
                rollback = contexts[-1] + n - context
                _require(0 <= rollback <= int(target[-1] == 2), "invalid target prefix after rollback")
            contexts.append(context)
        rows.append(n)
    if draft:
        _require(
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
            _require(0 <= take < n, "impossible acceptance")
            accepted += take
            verified += n - 1
            generated += 1 + take
        _require(
            0 < verified <= metrics["draft_tokens"] <= len(proposal)
            and metrics["verified_tokens"] == verified
            and metrics["accepted_tokens"] == accepted
            and verified == accepted + metrics["rejected_tokens"]
            and generated >= output,
            "MTP schedule disagrees with QSA",
        )
    else:
        _require(metrics is None and len(target) >= output, "incomplete AR execution")
    return target, proposal


def validate(reports, previous, options, tp, prompt, output, metrics):
    """Reconstruct all rank counters from target and draft invocations."""
    _, heads, draft = _options(options, tp)
    _require(
        type(prompt) is int and 3 <= prompt <= 16 and type(output) is int and 2 <= output <= 16,
        "invalid request size",
    )
    _require(previous is None or previous.keys() == reports.keys(), "missing prior workers")
    first = reports[0]["ri_tbe_fa"]
    _require(isinstance(first, dict), "missing worker report")
    steps = first.get("steps")
    target, proposal = _schedule(steps, heads, draft, prompt, output, metrics)
    digest, blocks = first.get("kernel_sha256"), first.get("block_dim")
    _require(
        isinstance(digest, str)
        and len(digest) == 64
        and not set(digest) - set("0123456789abcdef")
        and type(blocks) is int
        and 1 <= blocks <= 32,
        "invalid kernel identity",
    )
    for rank, report in reports.items():
        row = report["ri_tbe_fa"]
        prior = previous[rank]["ri_tbe_fa"] if previous else {}
        _require(
            isinstance(row, dict)
            and prior.get("kernel_sha256", digest) == digest
            and prior.get("block_dim", blocks) == blocks,
            "changed kernel",
        )
        layouts = {tuple(pair) for pair in prior.get("layouts", [])} | {(s[1], s[3]) for s in steps}
        calls = prior.get("calls", 0) + 10 * len(target) + len(proposal)
        expected = dict(
            request=prior.get("request", 0) + 1,
            calls=calls,
            verify_calls=calls,
            replays=calls,
            lse_checks=calls,
            heads=heads,
            sites=10 + draft,
            block_dim=blocks,
            shapes=len(layouts),
            fallbacks=0,
            max_context=max(prior.get("max_context", 0), max(s[2] for s in steps)),
            rows=prior.get("rows", 0) + 10 * sum(target) + sum(proposal),
            draft_calls=prior.get("draft_calls", 0) + len(proposal),
            draft_rows=prior.get("draft_rows", 0) + sum(proposal),
            graphs=1,
        )
        _require(
            row.keys() == expected.keys() | {"steps", "layouts", "kernel_sha256", "max_abs", "max_lse_abs"}
            and all(type(row[k]) is int and row[k] == v for k, v in expected.items())
            and row["steps"] == steps
            and row["layouts"] == sorted(map(list, layouts))
            and all(type(x) is int for pair in row["steps"] + row["layouts"] for x in pair)
            and row["kernel_sha256"] == digest,
            "different TP result or incomplete recording",
        )
        for name in ("max_abs", "max_lse_abs"):
            error = row[name]
            _require(
                type(error) in (int, float)
                and math.isfinite(error)
                and error >= prior.get(name, 0)
                and (name != "max_lse_abs" or error < 5e-3),
                "invalid local error",
            )
