# SPDX-License-Identifier: Apache-2.0
"""Exercise two DMA directions, gate normalization and a simulated TP sum."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_ri_pages import Native, record
from test_ri_segment import _layer
from tools import fast_worker_910a as fast
from tools import probe_ri_pages_910a as probe
from tools import ri_gdn_tail_910a as tail


class _Projection:
    def __init__(self, tp, rng):
        self.tp = tp
        self.weight = torch.randn(2048, 4096 // tp, generator=rng).mul_(0.01).half()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return torch.nn.functional.linear(x, self.weight) * self.tp, None


@pytest.fixture(autouse=True)
def _streams(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda _: NS(npu_stream=2)), raising=False)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")


def _case(tp=8, spec=True, ds=False, dtype=torch.float32):
    rng = torch.Generator().manual_seed(84)
    layer = _layer(tp, spec, 0, dtype, ds)
    layer.out_proj = _Projection(tp, rng)
    raw, conv, state = probe.pool(tp, spec, ds, dtype, "cpu")
    conv.copy_(layer.kv_cache[0])
    state.copy_(layer.kv_cache[1])
    layer.kv_cache = (conv, state)

    def inputs(n):
        packed = torch.randn(n, 12288 // tp, generator=rng).mul_(0.1).half()
        x, z = packed.split([8192 // tp, 4096 // tp], dim=-1)
        b, a = torch.randn(n, 64 // tp, generator=rng).half().chunk(2, -1)
        return x, b.contiguous(), a.contiguous(), z.view(n, -1, 128)

    return load_overlay("attention/gdn_910a.py"), raw, layer, inputs


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("spec", [True, False])
@pytest.mark.parametrize("ds", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("verify", [True, False])
def test_joined_graph_preserves_every_pool_byte_and_returns_one_sum(tp, spec, ds, dtype, verify):
    gdn, raw, layer, inputs = _case(tp, spec, ds, dtype)
    expected, conv, state = probe.pool(tp, spec, ds, dtype, "cpu")
    expected.copy_(raw)
    ref = NS(**dict(vars(layer), kv_cache=(conv, state)))
    checks = []

    def agree(errors):
        checks.append(errors)
        return errors

    op = tail.GdnTail(gdn, Native, verify, lambda x: x * tp, agree, record=record)
    schedule = [(3, (2,), 1), (2, (2, 6), 1), (2, (2, 6), 2), (1, (3, 4), 2), (2, (5, 1), 1)]
    saved = []
    with ExitStack() as stack:
        op.install(stack, [layer])
        for n, slots, resume in schedule:
            if not spec and n < 3:
                n, slots, resume = 1, slots[:1], 1
            args = inputs(n), slots, resume
            target = probe.forward(gdn, ref, *args, fresh=n == 3)
            want = torch.nn.functional.linear(target.flatten(1), layer.out_proj.weight) * tp
            core = probe.forward(gdn, layer, *args, fresh=n == 3)
            out, bias = layer.out_proj.forward(core.flatten(1))
            assert bias is None and tail.pages._bitwise_equal(target, core)
            assert torch.equal(raw, expected)
            saved.append((want, out))
        assert all(tail.pages._bitwise_equal(a, b) for a, b in saved)
        count = 1 + int(spec)
        checked = 4 if verify else count
        assert layer.out_proj.calls == 1 + checked
        assert checks == [[]] * (2 * checked)
        assert op.stats() == dict(
            calls=4,
            projections=4,
            prefills=1,
            verify_calls=checked,
            graphs=count,
            second_column=2 if spec else 0,
            rows=7 if spec else 4,
            sites=1,
            remaps=2,
        )
    assert op.closed and not op.graphs
    assert "forward" not in vars(layer.out_proj) and not hasattr(layer, "_ri_gdn_tail_910a")


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize("fault", ["out", "window", "core", "updates", "result", "physical", "page", "peer"])
def test_failed_replay_restores_pages_and_withholds_projection(fault, publish):
    gdn, raw, layer, inputs = _case()
    before = raw.clone()
    decisions = []

    @contextmanager
    def broken(region):
        with record(region) as run:

            def replay():
                run()
                if bool(region.step[3]) == publish:
                    if fault == "page":
                        region.pools[1][5].zero_()
                    elif fault != "peer":
                        getattr(region, fault).add_(1)

            yield replay

    def agree(errors):
        decisions.append(errors)
        if fault == "peer" and len(decisions) == 1 + publish:
            return {5: ["result"]}
        return errors

    with ExitStack() as stack:
        op = tail.GdnTail(gdn, Native, False, lambda x: x * 8, agree, record=broken)
        op.install(stack, [layer])
        with pytest.raises(RuntimeError, match=f"mismatch publish={publish}"):
            probe.forward(gdn, layer, inputs(1), (2, 5), 2)
        assert op.closed and not op.calls and op.pending is None
        assert torch.equal(raw, before) and len(decisions) == 1 + publish


def test_projection_is_bound_to_the_exact_custom_op_result():
    gdn, _, layer, inputs = _case()
    op = tail.GdnTail(gdn, Native, False, lambda x: x * 8, lambda e: e, record=record)
    with ExitStack() as stack:
        op.install(stack, [layer])
        x = probe.forward(gdn, layer, inputs(2), (4, 6), 1).flatten(1)
        with pytest.raises(RuntimeError, match="Unconsumed"):
            op.stats()
        with pytest.raises(RuntimeError, match="projection boundary"):
            layer.out_proj.forward(x.clone())
        with pytest.raises(RuntimeError, match="Unconsumed"):
            probe.forward(gdn, layer, inputs(2), (4, 6), 2)
        layer.out_proj.forward(x)
        with pytest.raises(RuntimeError, match="Missing"):
            layer.out_proj.forward(x)


@pytest.mark.parametrize("fault", ["norm", "weight", "cache", "gate", "padding", "slots"])
def test_stale_or_malformed_operands_fail_before_replay(fault):
    gdn, raw, layer, inputs = _case()
    op = tail.GdnTail(gdn, Native, False, lambda x: x * 8, lambda e: e, record=record)
    with ExitStack() as stack:
        op.install(stack, [layer])
        core = probe.forward(gdn, layer, inputs(2), (2, 3), 1)
        layer.out_proj.forward(core.flatten(1))
        saved = raw.clone()
        x, b, a, z = inputs(2)
        if fault == "norm":
            layer.norm.eps *= 2
        elif fault == "weight":
            layer.out_proj.weight = layer.out_proj.weight.clone()
        elif fault == "cache":
            layer.kv_cache = (layer.kv_cache[0], layer.kv_cache[1].clone())
        elif fault == "gate":
            z = z.float()
        elif fault == "padding":
            b = b[:1]
        with pytest.raises((RuntimeError, ValueError), match="storage|layout|inputs|slot"):
            probe.forward(gdn, layer, (x, b, a, z), (2, 2) if fault == "slots" else (2, 3), 2)
        assert torch.equal(raw, saved) and op.calls == 1


def test_worker_options_and_full_site_accounting(tmp_path):
    lib = tmp_path / "pages.so"
    lib.touch()
    flag = ("--ri-gdn-tail", str(lib))
    args = options(*flag)
    with pytest.raises(ValueError, match="unchunked"):
        fast.configuration(args)
    args.interleave_ids = None
    assert fast.configuration(args) == {"ri_gdn_tail": str(lib)}
    for conflict in ("ri_gdn", "ri_pages", "gdn", "ri_projection"):
        with pytest.raises(ValueError, match="conflicting"):
            fast.FastWorker().install_fast_910a(dict.fromkeys(("ri_gdn_tail", conflict), True), True)
    stats = dict(
        calls=150,
        rows=300,
        projections=150,
        prefills=30,
        sites=30,
        graphs=30,
        verify_calls=30,
        second_column=90,
        remaps=60,
    )

    def check(**changes):
        reports = [(i, {"ri_gdn_tail": dict(stats, **changes)}) for i in range(8)]
        fast.validate_reports(reports, 8, {"ri_gdn_tail": str(lib)}, False)

    check()
    for k, v in dict(projections=149, prefills=29, graphs=60, sites=29, verify_calls=31, rows=270).items():
        with pytest.raises(RuntimeError, match="coverage"):
            check(**{k: v})
