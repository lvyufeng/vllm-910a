# SPDX-License-Identifier: Apache-2.0
"""No CANN: recompute both blocks with the captured HC pointer tables."""

import ctypes as ct
import json
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from test_probe_ri_joined_tp8 import options  # noqa: F401
from test_probe_ri_pair_tp8 import _exercise_pair
from test_ri_native_bridge import rig  # noqa: F401
from test_ri_pair_gdn import _CpuLib, _driver
from tools import probe_ri_joined_tp8_910a as joined
from tools import probe_ri_pair_tp8_910a as probe
from tools import ri_pair_hc_910a as ri


def _make(hc, *, lab):
    driver = ri.Driver(hc, lab.mod, lab.path)
    driver.plans = []

    def install(site):
        assert all(not t.storage_offset() for t in site.buffers())
        saved = {p: (s, addresses) for p, s, addresses in lab.lib.descriptors}
        stream, args = saved[ct.addressof(site.command)]
        assert stream == 80 and saved[ct.addressof(site.warmup)] == (70, args)
        assert args == tuple(site.pointers)
        assert site.oracle is driver.live and site.eager is driver.eager
        driver.plans.append(site)

        def submit(region):
            assert region.execution.npu_stream == 70
            assert torch.isnan(site.scale).all()
            assert all(torch.isnan(t).all() for t in site.outputs[1:])
            assert all(t.isfinite().all() for t in (site.padded, site.inputs[1], site.outputs[0]))
            assert not site.padded[4 * site.n :].count_nonzero()
            site.scale.copy_(site.weight)
            assert lab.lib._combine(4 * site.n, *args, stream) == 0

        site.submit_hc = submit

    driver.install_replay = install
    lab.driver = driver
    return driver


@pytest.mark.parametrize("fault", [None, "hc-peer", "hc-padding", "hc-scale"])
def test_four_hc_sites_with_gdn_and_w8a8(monkeypatch, rig, fault):  # noqa: F811
    lib = _CpuLib()
    _exercise_pair(monkeypatch, True, fault, partial(_driver, lib=lib), partial(_make, lab=rig))
    driver = rig.driver
    assert driver.hc._hook is None
    if fault:
        # The failure is signalled only after both four-collective replays.
        assert lib.steps == 8 and len(driver.plans) == 4
        return
    assert len(rig.lib.descriptors) == 16 and len(driver.plans) == 8 and lib.steps == 48
    ptrs = [p for site in driver.plans for p in site.pointers]
    assert len(ptrs) == len(set(ptrs)) == 56
    all_injections = [next(iter(runtime._injection_buffers.values())) for runtime in (driver.eager, driver.live)]
    assert len({buf.data_ptr() for buf in all_injections} | set(ptrs)) == 58
    for site in driver.plans:
        assert site.checks == 8
        assert site.eager_checks == 2
        assert not site.padded[site.n * 4 :].any()
    stats = driver.stats()
    assert stats["hc_live_calls"] == stats["hc_ordinary_checks"] == 32
    assert stats["hc_eager_calls"] == 64 and 0 <= stats["hc_pair_max_abs"] <= ri.MAX_ABS


def _site(lab, rows=1):
    driver = ri.Driver(lab.mod.hc_910a, lab.mod, lab.path)
    mixer = NS(hc_norm=NS(weight=torch.linspace(-0.1, 0.1, 8192).half()), config=NS(rms_norm_eps=1e-6), hc_count=4)
    return ri._Site(driver, mixer, torch.empty(rows, 2048).half())


@pytest.mark.parametrize("fault", ["pointer", "rebind", "params", "eps", "alias", "weight", "view"])
def test_site_rejects_rebound_or_wrong_operands(rig, fault):  # noqa: F811
    site = _site(rig)
    site.check_storage()
    if fault == "pointer":
        site.pointers[0] = site.pointers[1]
    elif fault == "rebind":
        site.padded.data = site.padded.clone()
    elif fault == "params":
        site.params[0] = 2
    elif fault == "eps":
        site.mixer.config.rms_norm_eps = 0.01
    elif fault == "alias":
        site.outputs = site.outputs[0], site.inputs[1], site.outputs[2]
    elif fault == "view":
        site.inputs = *site.inputs[:2], site.inputs[2].clone()
    else:
        site.mixer.hc_norm.weight = site.weight.clone()
    with pytest.raises(RuntimeError, match="operands"):
        site.check_storage()
    assert not rig.lib.descriptors


@pytest.mark.parametrize("capture", [None, 12, 77])
def test_reject_wrong_or_aliased_hc_stream(rig, capture):  # noqa: F811
    site = _site(rig)
    region = NS(execution=NS(npu_stream=77))
    if capture is not None:
        region.capture_stream = NS(npu_stream=capture)
    with pytest.raises(RuntimeError, match="recording stream"):
        site.submit_hc(region)
    assert not rig.lib.descriptors


@pytest.mark.parametrize("fault", ["offset", "ordinary", "peer", "skip", "layout", "launch"])
def test_reject_invalid_hc_before_accepting_results(rig, fault):  # noqa: F811
    site = _site(rig)
    hidden, block = torch.randn(1, 8192).half(), torch.randn(1, 2048).half()
    inj = torch.randn(1, 272).half()[:, 256:260]
    pending = hidden, block, inj
    if fault in ("layout", "launch"):
        region = NS(execution=rig.stream)
        if fault == "layout":
            with pytest.raises(ValueError, match="layout"):
                site.record(region, (hidden, block.float(), inj))
        else:
            rig.lib.rc = 42
            with pytest.raises(RuntimeError, match="failed: 42"):
                site.record(region, pending)
        return
    if fault != "offset":
        pending = hidden, block, inj.clone()
    if fault == "ordinary":
        rig.lib.corrupt = 1
    if fault == "skip":
        site.oracle.active = False
    with pytest.raises(RuntimeError, match="HC live check failed"):
        site.live(pending, lambda errors: {3: ["stop"]} if fault == "peer" else {})
    assert not rig.lib.descriptors


@pytest.mark.parametrize("rows", [1, 2])
def test_offset_is_copied_to_native_base_and_oracle_is_separate(rig, rows):  # noqa: F811
    site = _site(rig, rows)
    hidden, block = torch.randn(rows, 8192).half(), torch.randn(rows, 2048).half()
    merged = torch.randn(rows, 260).half()
    view = merged[:, 256:260]
    assert view.storage_offset() == 256
    clean = view.clone(memory_format=torch.contiguous_format)
    site.live((hidden, block, clean), lambda errors: {})
    site.reference_pair((hidden, block, view))
    site.reference_pair((hidden, block, view))
    site.poison()
    site.record(NS(execution=rig.stream), (hidden, block, view))
    merged.zero_()
    assert site.audit() is None and torch.equal(site.inputs[2], clean)
    assert site.pointers[2] != view.data_ptr() and site.pointers[2] == site.padded.data_ptr()
    assert rig.lib.records[-1]["injection"][4 * rows :].count_nonzero() == 0
    site.eager_checks -= 1
    assert "private eager" in site.audit()


@pytest.mark.parametrize("fault", [None, "missing", "wrong-mode", "count", "nan", "large", "bool"])
def test_require_all_eight_combined_reports(tmp_path, fault):
    for rank in range(8):
        stats = dict(
            probe.COMBINED_EXPECTED, gdn_max_abs_raw=1e-7, gdn_max_abs_prefix=2e-7, hc_pair_max_abs=rank / 1000
        )
        if rank == 4:
            if fault == "missing":
                del stats["hc_pair_max_abs"]
            if fault == "count":
                stats["hc_replay_checks"] -= 1
            if fault == "wrong-mode":
                stats = dict(probe.GDN_EXPECTED, gdn_max_abs_raw=1e-7, gdn_max_abs_prefix=2e-7)
            if fault in ("nan", "large", "bool"):
                stats["hc_pair_max_abs"] = {"nan": float("nan"), "large": 0.021, "bool": False}[fault]
        report = dict(rank=rank, layer=None, graphs=2, checks=10, rows=15, max_abs=0.0001, pair=stats)
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(report))
    if fault:
        with pytest.raises(RuntimeError, match="rank 4"):
            joined._collect(tmp_path, None, True, True, True, combined=True)
    else:
        data = joined._collect(tmp_path, None, True, True, True, combined=True)
        assert data["synthetic_fused_gdn_hc_pair_per_rank"] == probe.COMBINED_EXPECTED
        assert data["hc_pair_max_abs"] == 0.007 and data["hc_max_abs"] == 0.0001
        with pytest.raises(RuntimeError, match="rank 0"):
            joined._collect(tmp_path, None, True, True, True)


@pytest.mark.parametrize("mode", [[], ["--check-pair"], ["--check-pair", "--ordered-pair"], ["--time-joined"]])
def test_hc_pair_requires_gdn_mode(monkeypatch, options, mode, capsys):  # noqa: F811
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        joined.main(options + ["--synthetic", "--pair-hc", *mode])
    assert "--pair-hc requires" in capsys.readouterr().err
