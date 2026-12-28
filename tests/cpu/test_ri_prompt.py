# SPDX-License-Identifier: Apache-2.0
"""CPU execution of the fixed-length GDN prompt body against live-length eager."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from tools import fast_worker_910a as fast
from tools import probe_ri_pages_910a as probe
from tools import ri_prompt_910a as ri


def make_layer(tp, ds, dtype, rand):
    raw, conv, state = probe.pool(tp, False, ds, dtype, "cpu")
    heads = 32 // tp
    conv.fill_(float("nan"))
    state.fill_(float("nan"))
    layer = NS(
        tp_size=tp,
        conv_kernel_size=4,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        activation="silu",
        conv1d=NS(weight=rand(8192 // tp, 1, 4), bias=None),
        A_log=rand(heads).float(),
        dt_bias=rand(heads),
        kv_cache=(conv, state),
        norm=NS(group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6, weight=rand(128)),
    )
    return raw, layer


@contextmanager
def record(region, *, fault=None):
    region.compute()
    assert region.x.shape[0] == 16

    def replay():
        assert not region.history.any() and not region.state.any()
        region.compute()
        if fault is not None:
            region.live(5)[fault].fill_(float("nan"))

    yield replay


@pytest.mark.parametrize("tp,ds", [(4, True), (8, False)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("verify", [False, True])
def test_fixed_shape_only_publishes_real_prefix(tp, ds, dtype, verify):
    gen = torch.Generator().manual_seed(111)
    rand = partial(torch.randn, dtype=torch.float16, generator=gen)
    gdn = load_overlay("attention/gdn_910a.py")
    op = ri.PromptReplay(gdn, verify=verify, record=record)
    layers = []
    for _ in range(2):
        raw, layer = make_layer(tp, ds, dtype, rand)
        reference, conv, state = probe.pool(tp, False, ds, dtype, "cpu")
        reference.copy_(raw)
        original = NS(**dict(vars(layer), kv_cache=(conv, state)))
        layer._ri_prompt_910a = partial(op, layer)
        layers.append((layer, raw, original, reference))
    rows = (5, 2, 16, 3, 15, 5, 2, 3)
    heads = 32 // tp
    for i, n in enumerate(rows):
        layer, raw, original, reference = layers[i % 2]
        args = (rand(n, 12288 // tp)[:, : 8192 // tp], *rand(n, 2 * heads).chunk(2, -1), rand(n, heads, 128))
        slots = (1 + i % 3,)
        expected = probe.forward(gdn, original, args, slots, 1, fresh=True)
        got = probe.forward(gdn, layer, args, slots, 1, fresh=True)
        assert ri._bitwise_equal(got, expected) and torch.equal(raw, reference)
        # Probe the transition into ordinary decode, with no graph call.
        decode = tuple(t[:1] for t in args)
        expected = probe.forward(gdn, original, decode, slots, 1)
        got = probe.forward(gdn, layer, decode, slots, 1)
        assert ri._bitwise_equal(got, expected) and torch.equal(raw, reference)
    assert op.stats() == dict(
        calls=8,
        sites=2,
        rows=sum(rows),
        graphs=1,
        verify_calls=8 if verify else 5,
        padded_rows=128,
        shapes={"2": 2, "3": 2, "5": 2, "15": 1, "16": 1},
    )
    op.close()
    assert op.region is None


@pytest.mark.parametrize("fault", [0, 1, 2])
def test_prompt_verification_stops_before_page_write(fault):
    gdn = load_overlay("attention/gdn_910a.py")
    raw, layer = make_layer(8, False, torch.float32, partial(torch.ones, dtype=torch.float16))
    before = raw.clone()
    op = ri.PromptReplay(gdn, record=partial(record, fault=fault))
    layer._ri_prompt_910a = partial(op, layer)
    args = tuple(torch.ones(5, *shape).half() for shape in ((1024,), (4,), (4,), (4, 128)))
    with pytest.raises(RuntimeError, match="before publication"):
        probe.forward(gdn, layer, args, (1,), 1, fresh=True)
    assert torch.equal(raw, before) and op.closed and op.calls == 0


def test_required_coverage_and_cli(monkeypatch):
    import argparse

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    parser = argparse.ArgumentParser()
    fast.add_options(parser)
    args = parser.parse_args(["--ri-prompt", "--check-fast"])
    vars(args).update(
        real=True,
        init_only=False,
        kv_cache_mib=256,
        max_tokens=8,
        mtp=False,
        tp_size=4,
        trace=None,
        trace_steps=None,
        trace_prefill=None,
        pd_role=None,
        pd_dir=None,
        int8_head=None,
        int8_moe=None,
        max_num_batched_tokens=8,
        prompt_ids=[1, 2, 3],
        interleave_ids=[4, 5],
    )
    options = fast.configuration(args)
    assert options == {"ri_prompt": True}
    for key, value in [("mtp", True), ("interleave_ids", [1]), ("max_num_batched_tokens", 2)]:
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{key: value})))
    report = dict(calls=30, verify_calls=30, sites=30, graphs=1, rows=150, padded_rows=480, shapes={"5": 30})

    def check(stats):
        return fast.validate_reports([(i, {"ri_prompt": stats}) for i in range(4)], 4, options, True)

    check(report)
    for bad in [dict(sites=29), dict(graphs=2), dict(shapes={"4": 30}), dict(padded_rows=159), dict(rows=100)]:
        with pytest.raises(RuntimeError, match="coverage"):
            check(dict(report, **bad))
