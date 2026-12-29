# SPDX-License-Identifier: Apache-2.0
"""Validate worker configuration and evidence independently of the device."""

import argparse
import sys
from types import SimpleNamespace as NS

import pytest

from tools import fast_worker_910a as fast


def options(*flags):
    parser = argparse.ArgumentParser()
    fast.add_options(parser)
    args = parser.parse_args(flags)
    vars(args).update(
        real=True,
        init_only=False,
        kv_cache_mib=256,
        max_tokens=8,
        mtp=False,
        tp_size=8,
        prompt_ids=[1, 2, 3],
        interleave_ids=[4, 5],
        max_num_batched_tokens=8,
        trace=None,
        trace_steps=None,
        trace_prefill=None,
        pd_role=None,
        pd_dir=None,
        int8_head=None,
        int8_moe=None,
    )
    return args


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")


def test_explicit_paths_and_conflicts(tmp_path):
    a, b = str(tmp_path / "experts.so"), str(tmp_path / "head.so")
    for name in ("experts.so", "head.so", "pages.so"):
        (tmp_path / name).touch()
    page = str(tmp_path / "pages.so")
    assert fast.configuration(options("--ri-pages", page, "--ri-int8", a, b)) == {
        "ri_int8": (a, b),
        "ri_pages": page,
    }
    for conflict in (("--ri-gdn",), ("--fused-gdn", b)):
        with pytest.raises(ValueError, match="GDN"):
            fast.configuration(options("--ri-pages", page, *conflict))
    for conflict in ("--ri-experts", "--fused-moe"):
        with pytest.raises(ValueError, match="FP16 expert hooks"):
            fast.configuration(options("--ri-int8", a, b, conflict, a))
    for head in (a, "missing.so"):
        with pytest.raises(ValueError, match="distinct"):
            fast.configuration(options("--ri-int8", a, head))
    args = options("--ri-int8", a, b)
    args.tp_size = 4
    with pytest.raises(ValueError, match="TP8"):
        fast.configuration(args)


@pytest.mark.parametrize("change", [dict(max_num_batched_tokens=17), dict(interleave_ids=[0] * 9)])
def test_reject_chunked_prompts(change):
    args = options("--ri-int8", "moe.so", "head.so")
    vars(args).update(change)
    with pytest.raises(ValueError, match="unchunked"):
        fast.configuration(args)


def test_ordered_arithmetic_is_an_isolated_repeatability_control():
    flag = "--check-ordered-segment"
    assert fast.configuration(options(flag, "--check-fast")) == {"ordered_segment": True}
    for flags in [
        (),
        ("--check-fast", "--observe-segment"),
        ("--check-fast", "--check-segment"),
        ("--check-fast", "--ri-gdn"),
    ]:
        with pytest.raises(ValueError):
            fast.configuration(options(flag, *flags))
    with pytest.raises(ValueError, match="alone"):
        fast.FastWorker().install_fast_910a({"ordered_segment": True}, False)


def test_worker_invokes_only_selected_installers_and_restores_on_failure(monkeypatch):
    calls = []
    model = object()
    runner = NS(get_model=lambda: model)
    worker = fast.FastWorker()
    worker.rank = 0
    worker.model_runner = runner
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))

    def pages(stack, owner, path, verify):
        assert (owner, path, verify) == (model, "page.so", True)
        stack.callback(calls.append, "pages")
        return NS(stats=lambda: {})

    def int8(stack, owner, expert, head, verify):
        assert (owner, expert, head, verify) == (runner, "moe.so", "head.so", True)
        stack.callback(calls.append, "int8")
        raise RuntimeError("unavailable head")

    monkeypatch.setitem(sys.modules, "ri_pages_910a", NS(attach=pages))
    monkeypatch.setitem(sys.modules, "ri_int8_910a", NS(attach=int8))
    with pytest.raises(RuntimeError, match="unavailable head"):
        worker.install_fast_910a({"ri_pages": "page.so", "ri_int8": ("moe.so", "head.so")}, True)
    worker.destroy_worker_extension()
    assert calls == ["int8", "pages"]
    for pair in (("ri_int8", "ri_experts"), ("ri_int8", "moe"), ("ri_pages", "ri_gdn"), ("ri_pages", "gdn")):
        with pytest.raises(ValueError, match="conflicting"):
            worker.install_fast_910a(dict.fromkeys(pair, True), True)


@pytest.mark.parametrize("verify", [True, False])
def test_single_stream_hc_option_and_report(tmp_path, monkeypatch, verify):
    lib = tmp_path / "hc.so"
    lib.touch()
    opts = fast.configuration(options("--stream-hc", str(lib)))
    assert opts == {"stream_hc": str(lib)}
    with pytest.raises(ValueError, match="without --fused-hc"):
        fast.configuration(options("--stream-hc", str(lib), "--fused-hc", str(lib)))
    worker = fast.FastWorker()
    worker.rank = 0
    events = []
    module = NS(install=lambda path, **kw: events.append((path, kw)), uninstall=lambda: events.append("off"))
    monkeypatch.setitem(sys.modules, fast._LIBRARIES["hc"], module)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    with pytest.raises(ValueError, match="conflicting"):
        worker.install_fast_910a(dict(opts, hc=str(lib)), verify)
    worker.install_fast_910a(opts, verify)
    worker.release_fast_910a()
    assert events == [(str(lib), dict(verify=verify, sync=False, single_stream=True)), "off"]
    stats = dict(
        calls=19,
        verify_calls=19 if verify else 0,
        attempts=19,
        fallbacks=0,
        sync=False,
        single_stream=True,
        stream_shapes=6,
        stream_checks=19 if verify else 6,
        verify=verify,
    )
    reports = [(i, {"stream_hc": dict(stats)}) for i in range(8)]
    fast.validate_reports(reports, 8, opts, verify)
    for key, value in dict(sync=True, single_stream=False, stream_checks=5, stream_shapes=7, fallbacks=1).items():
        reports[5][1]["stream_hc"] = dict(stats, **{key: value})
        with pytest.raises(RuntimeError, match="single-stream HC"):
            fast.validate_reports(reports, 8, opts, verify)


@pytest.mark.parametrize("path", ["ri_int8", "ri_pages"])
def test_require_evidence_from_every_rank_and_every_graph(path):
    if path == "ri_int8":
        report = dict(
            calls=320,
            verify_calls=320,
            layers=40,
            graphs=80,
            first_checks=80,
            head_calls=8,
            head_checked=8,
            head_graphs=1,
            rows=480,
            head_rows=8,
            fallbacks=0,
        )
        corruptions = dict(
            verify_calls=319,
            layers=39,
            first_checks=79,
            head_checked=7,
            head_graphs=0,
            head_rows=0,
            rows=479,
            fallbacks=1,
        )
    else:
        report = dict(calls=150, verify_calls=150, sites=30, graphs=30, rows=300, second_column=90, remaps=0)
        corruptions = dict(sites=29, graphs=29, verify_calls=149, rows=301, second_column=151, remaps=-1)

    def check(**changes):
        return fast.validate_reports(
            [(i, {path: dict(report, **changes)}) for i in range(8)], 8, {path: True}, True
        )

    check()
    for name, value in corruptions.items():
        with pytest.raises(RuntimeError, match="coverage|Unchecked"):
            check(**{name: value})


def test_observe_both_paths_but_never_replace_or_qualify():
    flags = ("--check-prefill-shapes", "--observe-segment")
    config = fast.configuration(options(*flags))
    assert config == {"prefill_shapes": True, "segment_drift": True}
    for flag in ("--check-fast", "--ri-projection", "--ri-gdn"):
        with pytest.raises(ValueError, match="Read-only"):
            fast.configuration(options(*flags, flag))
    with pytest.raises(ValueError, match="read-only"):
        fast.FastWorker().install_fast_910a(config, True)
    kinds = {"gdn_qkvz": 30, "gdn_ba": 30, "qsa_qkv": 10}
    stats = dict(
        calls=70,
        verify_calls=70,
        sites=70,
        registered=70,
        kinds=kinds,
        max_rows=16,
        shapes={"5": 70},
        padded_rows=1120,
        rows=350,
        drift={k: dict(samples=v, original=0, padded=1, cross=2, max_abs=0.125) for k, v in kinds.items()},
    )
    assert fast._valid_observation("prefill_shapes", stats, stats, 0)
    for broken in (dict(registered=69), dict(sites=60), dict(shapes={"4": 70}), dict(drift={})):
        data = dict(stats, **broken)
        assert not fast._valid_observation("prefill_shapes", data, data, 0)


def test_mtp_requires_both_sets_of_int8_graphs(tmp_path):
    paths = tuple(str(tmp_path / n) for n in ("moe.so", "head.so"))
    for name in ("moe.so", "head.so"):
        (tmp_path / name).touch()
    args = options("--ri-int8", *paths, "--check-fast")
    args.mtp = True
    config = fast.configuration(args)
    assert config == {"ri_int8_mtp": paths}
    stats = dict(
        calls=200,
        verify_calls=200,
        layers=40,
        graphs=80,
        first_checks=80,
        head_calls=5,
        head_checked=5,
        head_graphs=2,
        rows=520,
        head_rows=9,
        fallbacks=0,
    )
    draft = dict(
        calls=5,
        verify_calls=5,
        layers=1,
        graphs=2,
        first_checks=2,
        head_calls=5,
        head_checked=5,
        head_graphs=1,
        rows=13,
        head_rows=5,
        fallbacks=0,
    )
    stats.update({f"draft_{key}": value for key, value in draft.items()})

    def check(report, prior=None):
        return fast.validate_reports([(i, {"ri_int8_mtp": report}) for i in range(8)], 8, config, True, prior)

    prior = check(stats)
    for key, value in [("layers", 0), ("verify_calls", 4), ("fallbacks", 1), ("head_checked", 4), ("graphs", 0)]:
        with pytest.raises(RuntimeError, match="draft INT8"):
            check({**stats, "draft_" + key: value})
    with pytest.raises(RuntimeError, match="draft INT8"):
        check(
            dict(stats, calls=400, verify_calls=400, rows=1040, head_calls=10, head_rows=18, head_checked=10), prior
        )
    with pytest.raises(ValueError, match="conflicting"):
        fast.FastWorker().install_fast_910a({**config, "ri_experts": "lib.so"}, True)


@pytest.mark.parametrize("draft", [False, True])
def test_device_route_config_worker_and_reports(tmp_path, monkeypatch, draft):
    flag = "--ri-device-routes"
    with pytest.raises(ValueError, match="requires --ri-int8"):
        fast.configuration(options(flag))
    files = tuple(tmp_path / n for n in ("experts.so", "head.so"))
    for path in files:
        path.touch()
    args = options("--ri-int8", *map(str, files), flag)
    args.mtp = draft
    config = fast.configuration(args)
    name = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    assert config == {name: tuple(map(str, files))}
    worker = fast.FastWorker()
    worker.model_runner, worker.rank = object(), 0
    for other in ("ri_int8", "ri_int8_mtp", "ri_experts", "moe"):
        with pytest.raises(ValueError, match="conflicting"):
            worker.install_fast_910a({**config, other: True}, False)
    received = []

    def install(stack, owner, expert, head, verify, *, device_routes):
        received.append((owner, expert, head, verify, device_routes))
        return NS(stats=lambda: {})

    module = NS(**{"attach_mtp" if draft else "attach": install})
    monkeypatch.setitem(sys.modules, "ri_int8_910a", module)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    worker.install_fast_910a(config, False)
    worker.release_fast_910a()
    assert received == [(worker.model_runner, *map(str, files), False, True)]
    stats = {}
    for prefix, count in (("", 40), ("draft_", 1)):
        if prefix and not draft:
            continue
        values = dict(
            calls=6 * count,
            verify_calls=2 * count,
            rows=15 * count,
            graphs=2 * count,
            layers=count,
            first_checks=2 * count,
            fallbacks=0,
            head_calls=5,
            head_rows=10,
            head_checked=1,
            head_graphs=1,
            route_graphs=2,
            route_checks=6 * count,
            route_rows=15 * count,
            route_audits=2 * count,
        )
        stats.update({prefix + k: v for k, v in values.items()})

    def check(s):
        return fast.validate_reports([(rank, {name: s}) for rank in range(8)], 8, config, False)

    check(stats)
    for key in (k for k in stats if "route_" in k):
        with pytest.raises(RuntimeError, match="route checks"):
            check(dict(stats, **{key: stats[key] - 1}))
