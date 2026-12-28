# SPDX-License-Identifier: Apache-2.0
"""Exercise physical GDN transfers, including hybrid page strides, on CPU."""

import ctypes as ct
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from tools import probe_ri_pages_910a as probe
from tools import ri_pages_910a as ri


@pytest.fixture
def gdn():
    return load_overlay("attention/gdn_910a.py")


class Native:
    """Implement only the two DMA directions, using the actual native ABI."""

    @staticmethod
    def gdn_pages_bytes():
        return 128

    @staticmethod
    def gdn_pages_record(cmd, size, pointers, count, stream):
        assert count == 6 and size == 128
        conv, state, window, local, layout, step = pointers
        slots, cs, ss, cw, sw, rows, write, _ = (ct.c_int32 * 8).from_address(layout)
        first, second, offset, publish = (ct.c_int32 * 4).from_address(step)
        assert 0 < first < slots and 0 <= second < slots and first != second
        assert offset in (0, 1) and (second or not offset)
        if not write:
            ct.memmove(window, conv + 2 * first * cs, 2 * cw)
            ct.memmove(local, state + 2 * (second if offset else first) * ss, 2 * sw)
        elif publish:
            ct.memmove(conv + 2 * first * cs, window, 2 * cw)
            for i in range(rows):
                ct.memmove(state + 2 * (first, second)[i] * ss, local + 2 * i * sw, 2 * sw)
        return 0


@contextmanager
def record(region):
    region.execution = NS(npu_stream=1)
    before = [p.clone() for p in region.pools]
    region.compute()
    assert all(ri._bitwise_equal(x, y) for x, y in zip(before, region.pools, strict=True))
    yield region.compute


@pytest.fixture(autouse=True)
def cpu_stream(monkeypatch):
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda _: NS(npu_stream=2)), raising=False)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("ds", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("verify", [True, False])
def test_strided_pages_match_every_backing_byte(gdn, tp, spec, ds, dtype, verify):
    factory = partial(ri.PagedGdn, record=record)
    probe.verify(gdn, Native, tp, spec, ds, dtype, "cpu", factory=factory, check=verify)


@pytest.mark.parametrize("fault", ["unpublished", "publish", "address"])
def test_no_partial_commit_or_stale_page_pointer(gdn, fault):
    @contextmanager
    def broken(region):
        region.execution = NS(npu_stream=1)

        def run():
            region.compute()
            if fault == "unpublished":
                region.updates[1].add_(1)
            elif fault == "publish" and region.step[3]:
                region.pools[1][4].zero_()

        yield run

    raw, conv, state = probe.pool(8, True, False, torch.float32, "cpu")
    state.fill_(0.125)
    conv.fill_(0.125)
    layer = NS(
        kv_cache=(conv, state),
        conv_kernel_size=4,
        tp_size=8,
        num_k_heads=16,
        conv1d=NS(bias=None, weight=torch.ones(1024, 1, 4).half()),
        A_log=torch.zeros(4),
        dt_bias=torch.ones(4),
    )
    op = ri.PagedGdn(gdn, Native, record=broken)
    args = (layer, (2, 4), 1, torch.ones(2, 1024).half(), torch.ones(2, 4), torch.zeros(2, 4))
    if fault == "address":
        op(*args)
        layer.kv_cache = conv, state.clone()
    before = raw.clone()
    with pytest.raises((AssertionError, RuntimeError), match="packing mismatch|column mismatch|storage or layout"):
        op(*args)
    assert op.closed and not op.graphs and torch.equal(raw, before)


def test_overlapping_physical_components_rejected():
    raw, conv, state = probe.pool(4, True, False, torch.float32, "cpu")
    corrupt = raw[:, 32 : 32 + state[0].numel() * 4].view(torch.float32).view_as(state)
    with pytest.raises(ValueError, match="Aliased"):
        ri._layout(conv, corrupt, 2048, 8)
    with pytest.raises(ValueError, match="aligned"):
        ri._layout(conv.transpose(1, 2), state, 2048, 8)


@pytest.mark.parametrize("slots,offset", [((2, 2), 0), ((1, 0), 0), ((4,), 1), ((1, 7), 0), ((2, 4), -1)])
def test_reject_bad_address_before_any_graph(gdn, slots, offset):
    _, conv, state = probe.pool(8, True, False, torch.float32, "cpu")
    owner = NS(kv_cache=(conv, state), tp_size=8)
    op = ri.PagedGdn(gdn, Native)
    with pytest.raises(ValueError, match="slots or recovery"):
        op(owner, slots, offset, torch.zeros(1, 1024).half(), None, None)
    assert not op.graphs and not op.stats()["calls"]
