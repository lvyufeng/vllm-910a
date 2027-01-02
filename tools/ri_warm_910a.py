# SPDX-License-Identifier: Apache-2.0
"""Bounded repeated-request experiment for the two TP8 joined graphs.

Qualify one whole request before switching any reader to replay-only. Keep
actual inputs, device route guards, CPU rendezvous and handoffs on every run.
The schedule describes *worker* work, not accepted draft tokens. Never cache
model outputs or use the reference routes in place of live Top-K decisions.
"""

import math
import statistics
from contextlib import contextmanager


_ATTENTION = "ri_join_attention"
_JOINED = "ri_joined_bridge"
_TAIL = "ri_fused_gdn_tail"
_WARM = "ri_warm"
_TARGET_HEAD, _DRAFT_HEAD = 41, 42


def _require(ok, detail):
    if not ok:
        raise RuntimeError(f"Joined replay: {detail}")


def _reader(draft):
    return "ri_int8_mtp_routes" if draft else "ri_int8_routes"


def _routes(graph):
    # An independent snapshot: another layer overwrites this model's route
    # bank. Only the qualification pass sends route bits to the CPU group.
    import torch

    if __package__:
        from .ri_int8_910a import RouteTag
    else:
        from ri_int8_910a import RouteTag

    return RouteTag(
        graph.ids.detach().cpu().tolist(),
        graph.weights.detach().cpu().view(torch.int16).tolist(),
    )


class Warm:
    """A worker has exactly one outstanding request, explicitly armed by the driver."""

    def __init__(self, stack, ops, spec, draft):
        self.prompt, _, self.limit = spec
        self.attention, self.joined = ops[_ATTENTION], ops[_JOINED]
        self.tail = ops.get(_TAIL)
        self.pages = []
        self.page_steps = 0
        live = ops[_reader(draft)]
        self.models = (live.target, live.draft) if draft else (live,)
        self.hooks = {}
        self.request = 1
        self.reusing = self.closed = self.voted = False
        self.active = True
        self.pending = self.expected = None
        self.next_layer = 0
        self.schedule, self.routes = [], []
        self.extents = {}
        self.steps = self.preflights = self.replays = self.route_matches = 0
        self.frozen = None
        _require(self.attention.tp == 8 and self.attention.parent is self.joined, "wrong TP group or owner")
        _require(
            self.joined.verify and not self.joined.graphs and not self.attention.graphs, "expected fresh graphs"
        )
        stack.callback(self.close)
        for i, model in enumerate(self.models):
            _require(len(model.graphs) == (1 if i else 40), "wrong reader count")
            for site, hook in enumerate(model.hooks, 40 if i else 0):
                self.hooks[hook] = site
            self.hooks[model.head_hook] = _DRAFT_HEAD if i else _TARGET_HEAD
        for owner in (self.attention, self.joined, *self.hooks):
            _require(owner.warm is None, "already bound")
            owner.warm = self
            stack.callback(setattr, owner, "warm", None)
        self._bindings()

    def _bindings(self):
        """Check existing owners outside the timed generate() interval."""
        attention, joined = self.attention, self.joined
        _require(not self.closed and not attention.closed and not joined.closed, "closed session")
        _require(joined.attention is attention and joined.warm is attention.warm is self, "lost bridge")
        _require(joined.verify is joined.eager.verify is (not self.reusing), "wrong verification mode")
        banks = set()
        for i, model in enumerate(self.models):
            head = model.head_hook
            bank = model.graphs[0].routes
            _require(bank not in banks and not bank.closed and not bank.fixed_prompt, "wrong route bank")
            banks.add(bank)
            _require(
                not model.closed and model.processor.projection_hook is head and head.graph is model.head_replay,
                "lost head",
            )
            for hook, reader in zip(model.hooks, model.graphs, strict=True):
                site = self.hooks[hook]
                _require(
                    hook.graph is reader and hook.layer.quant_method.apply is hook and reader.routes is bank,
                    "lost reader",
                )
                if site:
                    owner = joined.sites[site - 1]
                    _require(owner.reader is reader and reader.join == owner._run, "wrong joined site")
                else:
                    _require(reader.join is None, "PLE boundary must stay local")
        for hook in self.hooks:
            reader = hook.graph
            _require(
                hook.installed
                and hook.warm is self
                and not reader.closed
                and not reader.fallbacks
                and reader.verify is (not self.reusing)
                and (hook.calls, hook.rows) == (reader.calls, reader.rows),
                "incomplete reader coverage",
            )
        # Preserve object identity as well as counts. Individual regions guard
        # the actual tensor addresses and stream before every replay.
        tables = [attention.graphs, joined.graphs, *(m.graphs[0].routes.graphs for m in self.models)]
        _require(getattr(attention, "tail", None) is self.tail, "wrong GDN owner")
        if self.tail is not None:
            tail = self.tail
            _require(
                tail.join is attention
                and tail.verify
                and not tail.closed
                and tail.pending is tail.receipt is None
                and len(tail.proofs) == tail.checked == 30 * len(self.pages)
                and tail.calls == tail.handoffs == self.request * tail.checked,
                "incomplete GDN handoff",
            )
            tables.extend((tail.graphs, tail.proofs))
        tables.extend(h.graph.graphs for h in self.hooks)
        return tuple(
            {key: (id(value), id(getattr(value, "replay", None))) for key, value in table.items()}
            for table in tables
        )

    def _event(self, site, n):
        event = [site, n]
        _require(self.active and self.steps < 128, "unarmed or excessive work")
        if self.reusing:
            _require(
                self.steps < len(self.schedule) and self.schedule[self.steps] == event, "changed worker schedule"
            )
        else:
            self.schedule.append(event)
        self.steps += 1

    def attend(self, index, n):
        # Called inside the pre-projection vote, even on prompt rows.
        _require(self.active and self.expected is None, "missing expert dispatch")
        if index in (0, 40):
            _require(self.next_layer == 0, "incomplete target pass")
            if not self.steps:
                _require(index == 0 and n == self.prompt, "unexpected initial prompt")
            self._event(index, n)
            self.rows = n
        else:
            _require(index == self.next_layer and self.rows == n, "out-of-order attention")
        self.expected = index, n
        self.next_layer = 0 if index >= 39 else index + 1

    def page(self, index, n, columns, offset):
        # All 30 sites already vote on the same span. Freeze only the logical
        # choice of column; the allocator remains free to move physical pages.
        self.attend(index, n)
        span = [n, columns, offset]
        if index == 0:
            previous = self.pages[self.page_steps - 1][0] if self.page_steps else 1
            _require(n <= columns <= len(self.models) and offset < previous, "invalid GDN recovery")
            if not self.reusing:
                self.pages.append(span)
            self.page_steps += 1
        _require(
            0 < self.page_steps <= len(self.pages) and self.pages[self.page_steps - 1] == span,
            "changed GDN recovery",
        )

    def reject(self, phase):
        self.attention._reject(phase, RuntimeError("invalid repeated dispatch"))

    @contextmanager
    def dispatch(self, hook, x):
        import torch

        # Local prompt, PLE and head calls rendezvous on return. For a joined
        # decode before_sum spends this same vote *before* any TP sum instead.
        try:
            site, reader = self.hooks[hook], hook.graph
            n = len(x)
            _require(self.active and self.pending is None and x.ndim == 2 and 1 <= n <= 16, "invalid reader call")
            _require(reader.verify is (not self.reusing) and not reader.closed, "inactive reader")
            if self.reusing:
                _require(n in reader.graphs, "new reader shape")
                _require(self._params(reader, n) == self.extents[site, n], "changed INT8 kernel parameters")
            if site >= _TARGET_HEAD:
                _require(self.expected is None and not self.next_layer, "premature vocabulary call")
                self._event(site, n)
                if self.reusing:
                    head = reader.graphs[n][0]
                    head.check_storage()
                    self.prepare((head.out,))
            else:
                _require(self.expected == (site, n), "wrong expert step")
                _require(not self.reusing or n in reader.routes.graphs, "new route shape")
                self.expected = None
            self.pending = site, n, reader
            yield
            if self.pending is not None:
                _require(site == 0 or site >= _TARGET_HEAD or n > 2, "missing joined preflight")
                if self.reusing:
                    out = head.out if site >= _TARGET_HEAD else reader.graphs[n].out
                    _require(torch.isfinite(out.detach().cpu()).all(), "missing or non-finite local INT8 result")
                self._vote(None if site >= _TARGET_HEAD else reader.graphs[n], False)
        except Exception as exc:
            if not self.attention.closed and not self.voted:
                self.pending = None
                self.attention._reject("reader", exc)
            raise
        finally:
            self.voted = False

    @staticmethod
    def _params(reader, n):
        return tuple(t.detach().cpu().tolist() for t in reader.op.params[n])

    def _vote(self, graph, first):
        site, n, reader = self.pending
        if not self.reusing:
            params = self._params(reader, n)
            _require(self.extents.setdefault((site, n), params) == params, "inconsistent INT8 kernel parameters")
        tag = None
        if graph is not None:
            _require(graph.op is reader.op and graph.n == n, "wrong route owner")
            staged = _routes(graph)
            if self.reusing:
                pos = self.route_matches % len(self.routes)
                _require((site, staged) == self.routes[pos], "route differs from checked request")
                self.route_matches += 1
            else:
                self.routes.append((site, staged))
                tag = staged
        self.pending = None
        self.voted = True
        self.attention._check("reader", lambda: (self.request, self.steps, site, n, first, tag))

    def before_sum(self, site, region, first):
        index, n, reader = self.pending
        graph = region.graph
        _require(index == site.index + 1 and site.reader is reader and n == region.n, "wrong TP expert")
        _require(first == (n not in reader.graphs) and not (self.reusing and first), "unqualified expert graph")
        if self.reusing:
            self.prepare((*region.outputs, graph.out, region.local))
        self._vote(graph, first)
        self.preflights += 1

        def check():
            region.expert.check_storage()
            _require(
                tuple(region.expert.pointers) == tuple(t.data_ptr() for t in region.expert.args),
                "changed descriptor",
            )
            _require(self.routes[-1] == (index, _routes(graph)), "changed recording routes")
            _require(self._params(reader, n) == self.extents[index, n], "changed recording parameters")
            return index, n

        return check

    @staticmethod
    def prepare(outputs):
        # Repeated inputs are intentional. Matching previous outputs must not
        # allow a missed launch to look like a successful replay.
        for out in outputs:
            out.fill_(float("nan"))

    def repeat(self, kind, index, region, replay):
        import torch

        def run():
            _require(self.reusing, "unexpected unchecked replay")
            replay()
            outputs = region.outputs
            if kind == "expert":
                outputs = (*outputs, region.graph.out, region.local)
            _require(all(torch.isfinite(t.detach().cpu()).all() for t in outputs), "missing or non-finite replay")
            return index, region.n

        self.attention._check(f"{kind} repeat", run)
        self.replays += int(kind == "expert")

    def stats(self):
        _require(
            self.active and not self.next_layer and self.expected is self.pending is None, "unfinished request"
        )
        _require(self.steps == len(self.schedule) and self.routes, "missing steps")
        _require(self.route_matches == (self.request - 1) * len(self.routes), "missing route matches")
        current = self._bindings()
        if self.reusing:
            _require(current == self.frozen, "recording replaced")
        else:
            self.frozen = current
        self.active = False
        report = dict(
            request=self.request,
            schedule=[e.copy() for e in self.schedule],
            route_matches=self.route_matches,
            preflights=self.preflights,
            attention_reuses=self.attention.reused,
            expert_reuses=self.replays,
        )
        if self.tail is not None:
            _require(self.page_steps == len(self.pages) > 0, "missing GDN recovery steps")
            report.update(
                pages=[s.copy() for s in self.pages],
                page_reuses=sum(r.reuses for r, _ in self.tail.graphs.values()),
            )
        return report

    def arm(self, request):
        def ready():
            _require(type(request) is int and request == self.request + 1 <= self.limit, "wrong request number")
            _require(not self.active and self.frozen is not None and self._bindings() == self.frozen, "not ready")
            return request, self.schedule, self.pages

        self.attention._check("arm", ready)
        self.joined.verify = self.joined.eager.verify = False
        for hook, site in self.hooks.items():
            hook.graph.verify = False
            if site < _TARGET_HEAD:
                hook.graph.guard_replay = True
        self.steps = self.page_steps = 0
        self.request = request
        self.reusing = self.active = True

    def close(self):
        self.active = False
        self.closed = True
        self.routes.clear()
        self.pages.clear()
        self.extents.clear()
        self.hooks.clear()
        self.frozen = self.pending = None


# Only these counters grow after qualification. In particular verify_calls,
# route_audits, eager_checked, first_checks and graph counts must stay frozen.
_WORK = {"calls", "rows", "draft_calls", "draft_rows"}
_BRIDGE_WORK = _WORK | {"prefills"}
_READER_WORK = {"calls", "rows", "route_checks", "route_rows", "head_calls", "head_rows"}
_READER_FIELDS = _READER_WORK | {
    "layers",
    "graphs",
    "verify_calls",
    "first_checks",
    "head_checked",
    "head_graphs",
    "fallbacks",
    "route_audits",
    "route_graphs",
}
_SCALED = {
    _ATTENTION: _BRIDGE_WORK | {"prefill_rows", "gdn_calls", "qsa_calls", "handoffs"},
    _JOINED: _BRIDGE_WORK | {"eager_calls", "eager_gates", "joined", "handoff_checks"},
    _TAIL: {"calls", "rows", "prefills", "prefill_rows", "projections", "second_column", "hc_handoffs"},
}
_ERRORS = {"hc_fp16_max", "bridge_fp16_max", "eager_fp16_max", "max_abs_raw", "max_abs_prefix"}


def _baseline(report, request, draft):
    result = {}
    for path, fields in report.items():
        if path == _WARM:
            continue
        scaled = _SCALED.get(path, _READER_WORK)
        if path == _reader(draft):
            required = _READER_FIELDS
            if draft:
                scaled = scaled | {"draft_" + k for k in _READER_WORK}
                required = required | {"draft_" + k for k in required}
            _require(isinstance(fields, dict) and required == fields.keys(), "wrong INT8 counters")
        _require(isinstance(fields, dict) and scaled <= fields.keys(), "missing counters")
        row = result[path] = {}
        for key, value in fields.items():
            if key in _ERRORS:
                _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid local error")
            else:
                _require(type(value) is int and value >= 0, "invalid counter")
            if key in scaled:
                _require(value % request == 0, "unequal work across repeats")
                value //= request
            row[key] = value
        if path == _TAIL:
            # The first request runs twice (dry, commit); all others run once.
            _require(row.get("replays") == (request + 1) * row["calls"], "wrong GDN replay count")
            row["replays"] = 2 * row["calls"]
            # Allocation is rank-local, not repeated work. Check its deltas
            # separately, omitting it from the normalized comparison only.
            _require("remaps" in row, "missing remaps")
            row["remaps"] = 0
    return result


def _check_schedule(schedule, base, draft, prompt, output, metrics):
    reader = base[_reader(draft)]
    _require(isinstance(schedule, list) and 2 <= len(schedule) <= 128, "missing schedule")
    events = {0: [], _TARGET_HEAD: []}
    if draft:
        events.update({40: [], _DRAFT_HEAD: []})
    for event in schedule:
        _require(
            isinstance(event, list) and len(event) == 2 and all(type(x) is int for x in event), "invalid event"
        )
        site, n = event
        _require(site in events, "unexpected model")
        if site in (_TARGET_HEAD, _DRAFT_HEAD):
            _require(len(events[site]) < len(events[0 if site == _TARGET_HEAD else 40]), "premature head")
        events[site].append(n)
    _require(schedule[0] == [0, prompt], "expected target prefill first")
    for prefix, count, site, head in (("", 40, 0, _TARGET_HEAD), ("draft_", 1, 40, _DRAFT_HEAD)):
        if site not in events:
            continue
        rows, heads = events[site], events[head]
        _require(
            len(rows) >= 2 and rows[0] == prompt and all(1 <= n <= 1 + draft for n in rows[1:]),
            "invalid row sequence",
        )
        if site:
            _require(0 < len(heads) <= len(rows) and all(n == 1 for n in heads), "wrong proposal head rows")
        else:
            _require(heads == [1, *rows[1:]], "wrong target head rows")
        for name, sites in ((_ATTENTION, 40), (_JOINED, 39)):
            for key, value in (("calls", len(rows) - 1), ("rows", sum(rows[1:]))):
                d = base[name]["draft_" + key]
                actual = d if site else base[name][key] - d
                _require(actual == value * (1 if site else sites), "wrong joined decode schedule")
        for key, value in dict(
            calls=count * len(rows),
            rows=count * sum(rows),
            graphs=count * len(set(rows)),
            head_calls=len(heads),
            head_rows=sum(heads),
            head_graphs=len(set(heads)),
        ).items():
            _require(reader.get(prefix + key) == value, f"incorrect {prefix}{key} for worker schedule")
    if draft:
        _require(
            isinstance(metrics, dict)
            and set(metrics) == {"draft_tokens", "verified_tokens", "accepted_tokens", "rejected_tokens"},
            "missing MTP counters",
        )
        _require(
            all(type(v) in (int, float) and math.isfinite(v) and int(v) == v and v >= 0 for v in metrics.values()),
            "invalid MTP counters",
        )
        verified, accepted = metrics["verified_tokens"], metrics["accepted_tokens"]
        _require(
            0 < verified <= metrics["draft_tokens"] <= len(events[_DRAFT_HEAD])
            and verified <= events[0].count(2)
            and verified == accepted + metrics["rejected_tokens"]
            and output <= len(events[0]) + accepted,
            "inconsistent MTP progress",
        )
    else:
        _require(metrics is None and output <= len(events[0]), "inconsistent AR progress")
    return events[0][1:]


def _check_pages(report, before, base, rows, draft, output, metrics):
    spans = report[_WARM].get("pages")
    _require(isinstance(spans, list) and len(spans) == len(rows), "missing GDN steps")
    if before is not None:
        _require(spans == before[_WARM]["pages"], "changed GDN recovery")
    previous = 1
    for n, span in zip(rows, spans, strict=True):
        _require(
            isinstance(span, list)
            and len(span) == 3
            and all(type(v) is int for v in span)
            and span[0] == n
            and n <= span[1] <= 1 + draft
            and 0 <= span[2] < min(span[1], previous),
            "invalid GDN span",
        )
        previous = n
    calls = 30 * len(rows)
    remaps = report[_TAIL]["remaps"] - (before[_TAIL]["remaps"] if before else 0)
    _require(0 <= remaps <= calls - (0 if before else 30), "impossible GDN remap count")
    _require(
        base["calls"] == calls
        and base["rows"] == 30 * sum(rows)
        and base["second_column"] == 30 * sum(s[2] for s in spans),
        "wrong GDN coverage",
    )
    if not draft:
        return
    # Recovery at step i+1 records acceptance at i. The final physical step
    # need not have a successor. Do not count speculative work after length.
    generated, verified, accepted = 1, 0, 0
    for i, n in enumerate(rows):
        if generated >= output:
            break
        take = spans[i + 1][2] if i + 1 < len(rows) else metrics["accepted_tokens"] - accepted
        _require(0 <= take < n, "invalid GDN acceptance")
        accepted += take
        verified += n - 1
        generated += 1 + take
    _require(
        generated >= output and verified == metrics["verified_tokens"] and accepted == metrics["accepted_tokens"],
        "GDN recovery differs from MTP decisions",
    )


def validate(reports, previous, tp, spec, draft, prompt, output, metrics):
    _require(tp == 8 and (prompt, output) == tuple(spec[:2]), "request size or TP changed")
    if previous is not None:
        _require(set(previous) == set(reports), "missing prior reports")
    cold = {}
    for rank, report in reports.items():
        warm = report[_WARM]
        _require(isinstance(warm, dict) and warm == reports[0][_WARM], "different worker schedules or counts")
        request = warm.get("request")
        before = previous[rank] if previous is not None else None
        expected = before[_WARM]["request"] + 1 if before is not None else 1
        _require(type(request) is int and request == expected <= spec[2], "out-of-order timing report")
        base = cold[rank] = _baseline(report, request, draft)
        schedule = warm.get("schedule")
        if before is not None:
            _require(
                schedule == before[_WARM]["schedule"] and base == _baseline(before, request - 1, draft),
                "changed coverage after qualification",
            )
        reader = base[_reader(draft)]
        rows = _check_schedule(schedule, base, draft, prompt, output, metrics)
        attn, experts = base[_ATTENTION]["calls"], base[_JOINED]["calls"]
        counts = dict(
            request=request,
            route_matches=(request - 1) * (reader["calls"] + reader.get("draft_calls", 0)),
            preflights=request * experts,
            attention_reuses=(request - 1) * attn,
            expert_reuses=(request - 1) * experts,
        )
        extra = {"schedule"}
        if _TAIL in base:
            _check_pages(report, before, base[_TAIL], rows, draft, output, metrics)
            extra.add("pages")
            counts["page_reuses"] = (request - 1) * base[_TAIL]["calls"]
        _require(
            set(warm) == counts.keys() | extra
            and all(type(warm[k]) is int and warm[k] == v for k, v in counts.items()),
            "wrong replay counts",
        )
    return cold


class Timing:
    """Driver: reject the entire series on drift; no dropping outliers."""

    def __init__(self, prompt, output, repeats, draft):
        self.prompt, self.output, self.repeats, self.draft = tuple(prompt), output, repeats, draft
        self.samples = []
        self.tokens = self.metrics = None

    def accept(self, engine, reports, prompt, tokens, metrics, elapsed):
        request = len(self.samples) + 1
        _require(
            reports.keys() == set(range(8)) and all(r[_WARM]["request"] == request for r in reports.values()),
            "missing worker acknowledgement",
        )
        _require(
            tuple(prompt) == self.prompt and len(tokens) == self.output and request <= self.repeats,
            "changed request",
        )
        _require(
            type(elapsed) in (float, int) and math.isfinite(elapsed) and elapsed > 0, "invalid generate duration"
        )
        if request == 1:
            self.paged = _TAIL in reports[0]
            self.tokens = tuple(tokens)
            self.metrics = dict(metrics) if metrics is not None else None
        _require(all((_TAIL in report) == self.paged for report in reports.values()), "changed paging mode")
        _require(self.tokens == tuple(tokens) and self.metrics == metrics, "tokens or MTP decisions changed")
        if request < self.repeats:
            ranks = engine.collective_rpc("arm_ri_reuse_910a", args=(request + 1,))
            _require(sorted(ranks) == list(range(8)), "incomplete worker transition")
        self.samples.append(elapsed)

    def summary(self):
        _require(len(self.samples) == self.repeats >= 5, "incomplete timing series")
        checked, warmup, *hot = self.samples
        median = statistics.median(hot)
        return dict(
            scope="generate",
            tp=8,
            mode="mtp" if self.draft else "ar",
            paged_gdn=self.paged,
            prompt_rows=len(self.prompt),
            output_rows=self.output,
            checked_s=checked,
            warmup_s=warmup,
            samples_s=hot,
            median_s=median,
            tokens_per_s=self.output / median,
            metrics=self.metrics,
        )
