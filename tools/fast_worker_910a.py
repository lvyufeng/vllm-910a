# SPDX-License-Identifier: Apache-2.0
"""Opt-in, isolated 910A acceleration. No hooks are installed during import."""

import importlib
import math
import os
from contextlib import ExitStack, contextmanager
from functools import partial


_TP4_INT8 = "ri_int8_tp4_prompt_routes"
_FIXED_INT8 = {"ri_int8_prompt_routes": False, "ri_int8_mtp_prompt_routes": True, _TP4_INT8: False}
_FIXED_CHAIN = {"ri_joined_bridge", "ri_join_attention", "ri_fused_gdn_tail"}
_INT8 = {"ri_int8", "ri_int8_mtp", "ri_int8_routes", "ri_int8_mtp_routes", *_FIXED_INT8}
_ORDERED_PAIRS = {"ordered_pair_int8", "native_pair_int8"}
_INT8_PAIRS = {"pair_int8", *_ORDERED_PAIRS}
_NATIVE_ERRORS = {"gdn_max_abs_raw", "gdn_max_abs_prefix", "hc_pair_max_abs"}
# Per step: live products read by the graph, intermediate checks across both replays.
_PAIR_COUNTS = {"pair_cuts": (16, 40), "pair_int8": (14, 44), **dict.fromkeys(_ORDERED_PAIRS, (0, 72))}
_BRIDGES = {"ri_bridge", "ri_fused_bridge", "ri_joined_bridge"}
_LIBRARIES = {
    "hc": "vllm_ascend.models.qwen4_exp.fused_hc_910a",
    "gdn": "vllm_ascend.attention.fused_gdn_910a",
    "moe": "vllm_ascend.ops.fused_moe.fused_fp16_910a",
}


def add_options(parser):
    group = parser.add_argument_group("experimental 910A execution (no defaults changed)")
    for key in _LIBRARIES:
        group.add_argument(f"--fused-{key}", metavar="DSO", help=f"Trusted local {key.upper()} library")
    group.add_argument(
        "--stream-hc", metavar="DSO", help="Submit fused HC on a single worker stream without per-launch drains"
    )
    group.add_argument("--ri-gdn", action="store_true", help="Replay live GDN spans on private model-RI workspaces")
    group.add_argument("--ri-pages", metavar="DSO", help="Read and update physical GDN pages inside model-RI")
    group.add_argument(
        "--ri-gdn-tail",
        metavar="DSO",
        help="Join GDN page transfers, gated norm and the TP output sum in one graph",
    )
    group.add_argument(
        "--ri-fused-gdn-tail",
        nargs=2,
        metavar=("PAGES_DSO", "GDN_DSO"),
        help="TP8: checked native paged GDN alone or through HC with --ri-join-attention",
    )
    group.add_argument(
        "--ri-prompt", action="store_true", help="Run fresh GDN prompts in a 16-row recurrence graph"
    )
    group.add_argument(
        "--check-segment", action="store_true", help="Check target blocks 4 and 5 on a read-only private graph"
    )
    group.add_argument(
        "--check-pair-cuts",
        action="store_true",
        help="Check two private layers using observed projection and expert products, never replacing live results",
    )
    group.add_argument(
        "--check-pair-int8",
        action="store_true",
        help="Recompute both routed experts in a private TP8 layer pair using this step's checked device routes",
    )
    group.add_argument(
        "--check-ordered-pair-int8",
        action="store_true",
        help="Check a private TP8 fixed-order W8A8 pair with live routes; report upstream drift separately",
    )
    group.add_argument(
        "--check-native-pair-int8",
        nargs=2,
        metavar=("GDN_DSO", "HC_DSO"),
        help="Check private native GDN, HC and W8A8 on target layers 4/5 with verified TP8 device routes",
    )
    group.add_argument(
        "--check-mtp-handoff",
        nargs=2,
        metavar=("GDN_DSO", "HC_DSO"),
        help="Check both private TP8 W8A8 graphs and the upstream k=1 feedback, proposal and rollback",
    )
    group.add_argument(
        "--observe-segment", action="store_true", help="Measure two-block drift without substituting any result"
    )
    group.add_argument(
        "--check-ordered-segment",
        action="store_true",
        help="Check private fixed-order products for repeatability; report upstream drift separately",
    )
    group.add_argument(
        "--check-draft-suffix",
        action="store_true",
        help="Check private TP8 k=1 replay from gated draft QSA rows to both predictor outputs",
    )
    group.add_argument(
        "--check-draft-int8",
        action="store_true",
        help="Check the TP8 k=1 W8A8 draft suffix using verified draft routes without replacing its outputs",
    )
    group.add_argument(
        "--check-prefill-shapes", action="store_true", help="Measure original and padded prompt projection drift"
    )
    group.add_argument(
        "--ri-int8",
        nargs=2,
        metavar=("EXPERT_DSO", "HEAD_DSO"),
        help="Replay TP8 W8A8 experts and vocabulary projection for the target and optional k=1 draft",
    )
    group.add_argument(
        "--ri-int8-tp4",
        nargs=2,
        metavar=("EXPERT_DSO", "HEAD_DSO"),
        help="One TP4 AR replica with fixed W8A8 prompts, device routes and vocabulary; use alone with --check-fast",
    )
    group.add_argument(
        "--ri-device-routes",
        action="store_true",
        help="With --ri-int8, validate device-resident int32 expert IDs and weights before each launch",
    )
    group.add_argument(
        "--ri-int8-prompt",
        action="store_true",
        help="Use one TP8 INT8 grid per expert layer for 3..16 prompt rows, alone or with checked GDN/HC and joined experts",
    )
    group.add_argument("--ri-experts", metavar="DSO", help="Replay FP16 expert kernels on one- and two-row batches")
    group.add_argument(
        "--ri-projection", action="store_true", help="Record attention output GEMM with a private HCCL sum"
    )
    group.add_argument(
        "--ri-bridge", action="store_true", help="Join the expert TP sum to the next delayed HC combine and norm"
    )
    group.add_argument(
        "--ri-fused-bridge",
        metavar="DSO",
        help="Replay the expert TP sum and native HC combine with a v2 HC library",
    )
    group.add_argument(
        "--ri-join-experts",
        action="store_true",
        help="Join W8A8 and local merge with the fused bridge (device routes; --check-fast or --time-ri-joined)",
    )
    group.add_argument(
        "--ri-join-attention",
        action="store_true",
        help="Join each attention output projection and TP sum to the following native HC (normally --check-fast)",
    )
    group.add_argument(
        "--time-ri-joined",
        action="store_true",
        help="TP8 only: check one request before timing both joined graphs, optionally with --ri-fused-gdn-tail",
    )
    attention = group.add_mutually_exclusive_group()
    attention.add_argument(
        "--ri-qsa", action="store_true", help="Use a fixed-width masked QSA graph for short dense prefixes"
    )
    attention.add_argument(
        "--ri-join-qsa",
        action="store_true",
        help="Include dense QSA and its output gate in --ri-join-attention (requires --check-fast)",
    )
    attention.add_argument("--tbe-fa", metavar="DIR", help="Trusted build of masked TBE attention for this TP size")
    attention.add_argument(
        "--ri-tbe-fa",
        metavar="DIR",
        help="Check one recorded masked TBE grid against eager TBE and paged QSA (alone with --check-fast)",
    )
    group.add_argument(
        "--check-fast", action="store_true", help="Compare accelerated and eager execution on the same inputs"
    )


def _tp4_devices():
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 4 or len(set(visible)) != 4 or not set(visible) <= set("01234567"):
        raise ValueError("TP4 W8A8 requires four distinct ASCEND_RT_VISIBLE_DEVICES from 0..7")
    return tuple(map(int, visible))


def configuration(args):
    from pathlib import Path

    options = {k: getattr(args, f"fused_{k}") for k in _LIBRARIES if getattr(args, f"fused_{k}") is not None}
    timing = args.time_ri_joined
    if getattr(args, "ri_join_qsa", False) and (
        not args.ri_join_attention or args.check_fast is not True or timing or not 2 <= args.max_tokens <= 16
    ):
        raise ValueError(
            "Use --ri-join-qsa with --ri-join-attention, --check-fast and 2..16 outputs, without timing"
        )
    if timing and (
        args.check_fast
        or not args.ri_join_attention
        or not args.ri_join_experts
        or args.interleave_ids is not None
        or getattr(args, "logprobs", None) is not None
        or not 5 <= getattr(args, "repeat", 0) <= 32
        or not 2 <= args.max_tokens <= 16
    ):
        raise ValueError(
            "--time-ri-joined needs both joins, 5..32 repeats and 2..16 outputs without interleaving, logprobs or --check-fast"
        )
    tp4 = args.ri_int8_tp4 is not None
    if tp4 and (args.ri_int8 is not None or args.tp_size != 4 or args.mtp or args.check_fast is not True):
        raise ValueError("Use --ri-int8-tp4 alone with TP4 AR and --check-fast")
    if args.ri_device_routes and args.ri_int8 is None:
        raise ValueError("--ri-device-routes requires --ri-int8")
    if args.ri_int8_prompt and (not args.ri_device_routes or not args.check_fast):
        raise ValueError("--ri-int8-prompt requires --ri-int8, --ri-device-routes and --check-fast")
    if args.ri_join_experts and (
        not args.ri_device_routes or args.ri_fused_bridge is None or not (args.check_fast or timing)
    ):
        raise ValueError(
            "--ri-join-experts requires --ri-int8, --ri-device-routes, --ri-fused-bridge and --check-fast or --time-ri-joined"
        )
    if args.ri_join_attention and (args.ri_fused_bridge is None or not (args.check_fast or timing)):
        raise ValueError("--ri-join-attention requires --ri-fused-bridge and --check-fast or --time-ri-joined")
    if args.stream_hc is not None:
        if "hc" in options or args.tp_size not in (4, 8):
            raise ValueError("--stream-hc requires TP4/8 without --fused-hc")
        options["stream_hc"] = args.stream_hc
    if args.ri_fused_bridge is not None:
        if args.ri_bridge:
            raise ValueError("Choose only one expert/HC bridge")
        options["ri_fused_bridge"] = args.ri_fused_bridge
    if args.ri_pages is not None:
        if "gdn" in options or args.ri_gdn:
            raise ValueError("--ri-pages cannot be combined with other GDN implementations")
        options["ri_pages"] = args.ri_pages
    if args.ri_gdn_tail is not None:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            {"gdn", "ri_pages"} & options.keys()
            or args.ri_gdn
            or args.ri_projection
            or args.tp_size not in (4, 8)
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError(
                "--ri-gdn-tail needs TP4/8, unchunked 3..16 row prompts and exclusive GDN/projection hooks"
            )
        options["ri_gdn_tail"] = args.ri_gdn_tail
    if args.ri_experts is not None:
        if "moe" in options:
            raise ValueError("--ri-experts and --fused-moe are alternative expert implementations")
        options["ri_experts"] = args.ri_experts
    recorded_fa = getattr(args, "ri_tbe_fa", None)
    if not (
        options
        or args.ri_gdn
        or args.ri_qsa
        or args.ri_projection
        or args.ri_bridge
        or args.tbe_fa is not None
        or recorded_fa is not None
        or tp4
        or args.ri_int8 is not None
        or args.ri_fused_gdn_tail is not None
        or args.check_segment
        or args.check_pair_cuts
        or args.check_pair_int8
        or args.check_ordered_pair_int8
        or args.check_native_pair_int8 is not None
        or args.check_mtp_handoff is not None
        or args.check_ordered_segment
        or args.check_draft_suffix
        or args.check_draft_int8
        or args.observe_segment
        or args.check_prefill_shapes
        or args.ri_prompt
    ):
        if args.check_fast:
            raise ValueError("--check-fast needs an acceleration option")
        return None
    if not args.real or args.init_only or args.kv_cache_mib != 256 or args.max_tokens < 2:
        raise ValueError("910A acceleration requires --real generation, >=2 outputs, --kv-cache-mib 256")
    if any(
        (args.trace, args.trace_steps, args.trace_prefill, args.pd_role, args.pd_dir, args.int8_head, args.int8_moe)
    ):
        raise ValueError("Test 910A acceleration without traces, PD or separate eager INT8 hooks")
    if args.mtp and args.tp_size != 8:
        raise ValueError("Accelerated MTP requires TP8")
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("Set TASK_QUEUE_ENABLE=0 before initializing torch-npu")
    if args.ri_gdn and "gdn" in options:
        raise ValueError("--ri-gdn and --fused-gdn are alternative state transitions")
    for k, v in options.items():
        p = Path(v)
        if p.suffix != ".so" or not p.is_file():
            option = f"--fused-{k}" if k in _LIBRARIES else "--" + k.replace("_", "-")
            raise ValueError(f"{option} requires a trusted local .so file")
        options[k] = str(p.resolve())
    if args.ri_gdn:
        options["ri_gdn"] = True
    if args.ri_prompt:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            args.mtp
            or args.tp_size not in (4, 8)
            or "gdn" in options
            or args.max_num_batched_tokens > 16
            or not all(2 <= len(p) <= args.max_num_batched_tokens for p in prompts)
        ):
            raise ValueError("--ri-prompt requires 2..16 unchunked AR rows, TP4/8, and no fused GDN")
        options["ri_prompt"] = True
    if args.ri_int8 is not None or tp4:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if args.max_num_batched_tokens > 16 or not all(
            1 <= len(prompt) <= args.max_num_batched_tokens for prompt in prompts
        ):
            raise ValueError("Use unchunked prompts of 1..16 tokens and a batch budget <=16")
        if tp4 and options:
            raise ValueError("TP4 W8A8 is an exclusive AR check")
        if not tp4 and (args.tp_size != 8 or "moe" in options or "ri_experts" in options):
            raise ValueError("--ri-int8 requires TP8 without FP16 expert hooks")
        expert, head = map(Path, args.ri_int8_tp4 if tp4 else args.ri_int8)
        if any(p.suffix != ".so" or not p.is_file() for p in (expert, head)) or expert.samefile(head):
            flag = "--ri-int8-tp4" if tp4 else "--ri-int8"
            raise ValueError(f"{flag} requires two distinct trusted local .so files (experts, head)")
        if tp4:
            _tp4_devices()
            if any(len(p) < 3 for p in prompts):
                raise ValueError("TP4 W8A8 requires 3..16 row prompts")
            key = _TP4_INT8
        else:
            key = "ri_int8_mtp" if args.mtp else "ri_int8"
            if args.ri_device_routes:
                key += "_routes"
        options[key] = (str(expert.resolve()), str(head.resolve()))
    if args.ri_qsa:
        options["ri_qsa"] = True
    if getattr(args, "ri_join_qsa", False):
        options["ri_join_qsa"] = True
    if args.ri_projection:
        options["ri_projection"] = "mtp" if args.mtp else "ar"
    if args.ri_bridge or "ri_fused_bridge" in options:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            {"stream_hc", "hc"} & options.keys()
            or args.tp_size not in (4, 8)
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError("An expert/HC bridge requires TP4/8, unchunked 3..16 row prompts and no other HC hook")
        mode = "mtp" if args.mtp else "ar"
        if args.ri_bridge:
            options["ri_bridge"] = mode
        elif args.ri_join_experts:
            options["ri_joined_bridge"] = (mode, options.pop("ri_fused_bridge"))
        else:
            options["ri_fused_bridge"] = (mode, options["ri_fused_bridge"])
    if args.tbe_fa is not None:
        if not args.tbe_fa or not Path(args.tbe_fa).is_dir():
            raise ValueError("--tbe-fa requires a trusted local build directory")
        options["tbe_fa"] = str(Path(args.tbe_fa).resolve())
    if recorded_fa is not None:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            options
            or args.check_fast is not True
            or args.tp_size not in (4, 8)
            or not recorded_fa
            or not Path(recorded_fa).is_dir()
            or args.max_tokens > 16
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError(
                "Use --ri-tbe-fa DIR alone with --check-fast, TP4/8, 3..16 prompt rows and 2..16 outputs"
            )
        options["ri_tbe_fa"] = (str(Path(recorded_fa).resolve()), args.tp_size, args.mtp)
    if args.check_segment:
        if options or not args.check_fast or args.tp_size not in (4, 8):
            raise ValueError("Use --check-segment alone with --check-fast and TP4/TP8")
        options["segment"] = True
    if args.check_pair_cuts:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            options
            or not args.check_fast
            or args.tp_size not in (4, 8)
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError("Use --check-pair-cuts alone with --check-fast, TP4/8 and 3..16 unchunked rows")
        options["pair_cuts"] = True
    pairs = [key for key in _INT8_PAIRS if getattr(args, "check_" + key) not in (None, False)]
    if pairs:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        required = "ri_int8_mtp_routes" if args.mtp else "ri_int8_routes"
        if (
            set(options) != {required}
            or len(pairs) != 1
            or not args.check_fast
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError(
                "Select one INT8 pair check with --ri-int8, --ri-device-routes, --check-fast and 3..16 unchunked rows"
            )
        if pairs[0] == "native_pair_int8":
            options[pairs[0]] = _native_paths(args.check_native_pair_int8, options[required])
        else:
            options[pairs[0]] = required
    if args.check_ordered_segment:
        if options or not args.check_fast or args.tp_size not in (4, 8):
            raise ValueError("Use --check-ordered-segment alone with --check-fast and TP4/TP8")
        options["ordered_segment"] = True
    if args.check_draft_suffix:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            options
            or not args.check_fast
            or not args.mtp
            or args.tp_size != 8
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError("Use --check-draft-suffix alone with --check-fast, TP8 MTP and 3..16 unchunked rows")
        options["draft_suffix"] = True
    if args.check_draft_int8:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            set(options) != {"ri_int8_mtp_routes"}
            or not args.check_fast
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError(
                "Use --check-draft-int8 only with TP8 MTP, --ri-int8, --ri-device-routes, --check-fast "
                "and 3..16 unchunked rows"
            )
        options["draft_int8"] = "ri_int8_mtp_routes"
    if args.observe_segment or args.check_prefill_shapes:
        if options or args.check_fast or args.tp_size not in (4, 8):
            raise ValueError("Read-only drift observations cannot qualify or replace computation")
        if args.check_prefill_shapes:
            prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
            if (
                args.mtp
                or args.max_num_batched_tokens > 16
                or not all(2 <= len(p) <= args.max_num_batched_tokens for p in prompts)
            ):
                raise ValueError("Observe prefill projections with 2..16 unchunked AR rows")
            options["prefill_shapes"] = True
        if args.observe_segment:
            options["segment_drift"] = True
    if args.ri_fused_gdn_tail is not None:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            (options and not args.ri_join_attention)
            or args.tp_size != 8
            or not (args.check_fast or timing)
            or not all(3 <= len(p) <= args.max_num_batched_tokens <= 16 for p in prompts)
        ):
            raise ValueError(
                "Use --ri-fused-gdn-tail alone or with --ri-join-attention, TP8, --check-fast and unchunked 3..16 row prompts; "
                "--time-ri-joined is only available with both joins"
            )
        options["ri_fused_gdn_tail"] = _tail_paths(args.ri_fused_gdn_tail)
    if args.ri_int8_prompt:
        reader = "ri_int8_mtp_routes" if args.mtp else "ri_int8_routes"
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        fixed = "ri_int8_mtp_prompt_routes" if args.mtp else "ri_int8_prompt_routes"
        options[fixed] = options.pop(reader)
        keys = set(options) | ({"ri_join_attention"} if args.ri_join_attention else set())
        if not _fixed_options(keys, fixed) or any(len(p) < 3 for p in prompts):
            raise ValueError(
                "Use 3..16 row INT8 prompts alone, with AR --ri-prompt, or with the full joined GDN/HC path"
            )
    if args.check_mtp_handoff is not None:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            set(options) != {"ri_int8_mtp_routes"}
            or args.check_fast is not True
            or not 2 <= args.max_tokens <= 16
            or any(len(p) < 3 for p in prompts)
        ):
            raise ValueError(
                "Use --check-mtp-handoff only with verified TP8 k=1 INT8 device routes, 3..16 inputs and 2..16 outputs"
            )
        options["mtp_handoff"] = _native_paths(args.check_mtp_handoff, options["ri_int8_mtp_routes"])
    if args.ri_join_attention:
        options["ri_join_attention"] = "ri_joined_bridge" if args.ri_join_experts else "ri_fused_bridge"
        _attention_options(options, args.check_fast or timing, args.mtp)
    if timing:
        options["ri_warm"] = (len(args.prompt_ids), args.max_tokens, args.repeat)
        _warm_options(options, args.check_fast, args.mtp)
    if tp4 and set(options) != {_TP4_INT8}:
        raise ValueError("TP4 W8A8 is an exclusive AR check")
    return options


def _fixed_options(keys, name):
    if keys == {name}:
        return True
    if name == _TP4_INT8:
        return False
    if not _FIXED_INT8[name] and keys == {name, "ri_prompt"}:
        return True
    chain = _FIXED_CHAIN | {name}
    return chain <= keys and keys - chain in (set(), {"ri_qsa"}, {"ri_join_qsa"})


def _joined_reader(keys, draft):
    fixed = "ri_int8_mtp_prompt_routes" if draft else "ri_int8_prompt_routes"
    if fixed in keys:
        return fixed
    return "ri_int8_mtp_routes" if draft else "ri_int8_routes"


def _warm_options(options, verify, draft):
    reader = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    spec = options["ri_warm"]
    if (
        verify is not False
        or options.keys() - {"ri_fused_gdn_tail"} != {"ri_warm", "ri_join_attention", "ri_joined_bridge", reader}
        or options["ri_join_attention"] != "ri_joined_bridge"
        or not isinstance(spec, (tuple, list))
        or len(spec) != 3
        or any(type(n) is not int for n in spec)
        or not (3 <= spec[0] <= 16 and 2 <= spec[1] <= 16 and 5 <= spec[2] <= 32)
    ):
        raise ValueError("Expected only TP8 joined attention, W8A8 and HC for --time-ri-joined")
    return {k: v for k, v in options.items() if k != "ri_warm"}


def _attention_options(options, verify, draft):
    from pathlib import Path

    source = options["ri_join_attention"]
    if verify is not True or source not in ("ri_fused_bridge", "ri_joined_bridge") or source not in options:
        raise ValueError("Expected one verified native bridge for attention replay")
    expected = {source, "ri_join_attention"}
    chain = "ri_fused_gdn_tail" in options
    if "ri_join_qsa" in options:
        if options["ri_join_qsa"] is not True or {"ri_qsa", "ri_gdn", "ri_pages"} & options.keys():
            raise ValueError("Expected only the joined QSA path with optional fused GDN tail")
        expected.add("ri_join_qsa")
    if chain:
        expected.add("ri_fused_gdn_tail")
    if source == "ri_joined_bridge":
        reader = _joined_reader(options, draft)
        expected.add(reader)
    bridge = options[source]
    if (
        not isinstance(bridge, (tuple, list))
        or len(bridge) != 2
        or bridge[0] != ("mtp" if draft else "ar")
        or not isinstance(bridge[1], str)
        or not bridge[1].endswith(".so")
        or not Path(bridge[1]).is_file()
        or options.keys() - expected - ({"ri_qsa"} if chain else {"ri_gdn", "ri_pages", "ri_qsa"})
        or not expected <= options.keys()
    ):
        raise ValueError("Conflicting attention/HC replay options or mismatched mode")
    libs = ()
    if source == "ri_joined_bridge":
        libs = options[reader]
        if (
            not isinstance(libs, (tuple, list))
            or len(libs) != 2
            or any(
                not isinstance(lib, str)
                or not lib.endswith(".so")
                or not Path(lib).is_file()
                or Path(lib).samefile(bridge[1])
                for lib in libs
            )
            or Path(libs[0]).samefile(libs[1])
        ):
            raise ValueError("Expected three distinct local attention/HC and INT8 libraries")
    if chain:
        pages, gdn = _tail_paths(options["ri_fused_gdn_tail"])
        if any(Path(p).samefile(other) for p in (pages, gdn) for other in (bridge[1], *libs)):
            raise ValueError("Paged GDN, HC and INT8 libraries must be distinct")


def _tail_paths(paths):
    from pathlib import Path

    if not isinstance(paths, (list, tuple)) or len(paths) != 2 or not all(isinstance(s, str) for s in paths):
        raise ValueError("Expected a page library and a GDN recording library")
    pages, gdn = map(Path, paths)
    if any(p.suffix != ".so" or not p.is_file() for p in (pages, gdn)) or pages.samefile(gdn):
        raise ValueError("Expected distinct trusted page and GDN .so files")
    return str(pages.resolve()), str(gdn.resolve())


def _native_paths(paths, readers):
    from pathlib import Path

    if any(not isinstance(group, (list, tuple)) or len(group) != 2 for group in (paths, readers)):
        raise ValueError("Expected GDN, HC and two INT8 libraries")
    values = (*paths, *readers)
    if not all(isinstance(v, str) and v.endswith(".so") and Path(v).is_file() for v in values):
        raise ValueError("The native pair requires trusted local .so files")
    files = [Path(v).resolve(strict=True) for v in values]
    if any(p.samefile(q) for i, p in enumerate(files) for q in files[:i]):
        raise ValueError("The native pair requires four distinct libraries")
    return tuple(map(str, files[:2]))


@contextmanager
def session(engine, options, tp, verify):
    """Release every responding worker even when generation or validation fails."""
    primary = None
    try:
        ranks = engine.collective_rpc("install_fast_910a", args=(options, verify))
        if sorted(ranks) != list(range(tp)):
            raise RuntimeError("Incomplete 910A accelerator installation")
        print(f"FAST_READY ops={sorted(options)} verify={verify} ranks={tp}", flush=True)
        yield
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            ranks = engine.collective_rpc("release_fast_910a")
            if sorted(ranks) != list(range(tp)):
                raise RuntimeError("Incomplete 910A accelerator release")
            print(f"FAST_RELEASED ranks={tp}", flush=True)
        except Exception as error:
            if primary is None:
                raise
            # A dead engine may reject RPCs. vLLM also invokes the worker's
            # destroy hook during shutdown. Do not mask the original error.
            primary.add_note(f"910A accelerator release RPC also failed: {error}")


def _valid_observation(name, stats, baseline, last):
    # Rank-local differences are the measurement, not an equality verdict.
    def summary(report):
        skip = {"drift"} | (_NATIVE_ERRORS if name == "native_pair_int8" else set())
        return {key: value for key, value in report.items() if key not in skip}

    if summary(stats) != summary(baseline):
        return False
    drift, calls = stats.get("drift", {}), stats["calls"]
    if not drift or not all(math.isfinite(d["max_abs"]) and d["max_abs"] >= 0 for d in drift.values()):
        return False
    if name in ("segment_drift", "ordered_segment", "draft_suffix", "draft_int8", *_ORDERED_PAIRS):
        ordered = name != "segment_drift"
        if name in ("draft_suffix", "draft_int8"):
            if stats["graphs"] != 1 + int(calls < stats["rows"] < 2 * calls):
                return False
        elif not (0 <= stats["second_column"] <= calls and 0 <= stats["remaps"] < calls):
            return False
        return (
            set(drift) == {"live_eager", "eager_repeat", "eager_ri", "ri_repeat", "live_ri"}
            and stats["verify_calls"] == (calls if ordered else 0)
            and (
                not ordered
                or (
                    drift["live_eager"] == drift["live_ri"]
                    and all(
                        drift[key] == {"changed": 0, "max_abs": 0.0, "components": {}}
                        for key in ("eager_repeat", "eager_ri", "ri_repeat")
                    )
                )
            )
            and 1 <= stats["graphs"] <= min(calls, 2)
            and calls <= stats["rows"] <= 2 * calls
            and all(
                0 <= d["changed"] <= calls and all(0 < n <= d["changed"] for n in d["components"].values())
                for d in drift.values()
            )
        )
    kinds = {"gdn_qkvz": 30, "gdn_ba": 30, "qsa_qkv": 10}
    return (
        calls - last == 70
        and stats["verify_calls"] == calls
        and stats["sites"] == stats["registered"] == 70
        and stats["kinds"] == kinds
        and drift.keys() == kinds.keys()
        and stats["max_rows"] == 16
        and stats["padded_rows"] == 16 * calls
        and sum(stats["shapes"].values()) == calls
        and all(2 <= int(k) <= 16 and v > 0 and not v % 70 for k, v in stats["shapes"].items())
        and sum(int(k) * v for k, v in stats["shapes"].items()) == stats["rows"]
        and all(
            d["samples"] == kinds[kind] * (calls // 70)
            and all(0 <= d[k] <= d["samples"] for k in ("original", "padded", "cross"))
            for kind, d in drift.items()
        )
    )


def _check_int8(stats, previous, verify, rank, *, draft=False, routes=False):
    prefix, count = ("draft_", 1) if draft else ("", 40)
    branch = {k.removeprefix(prefix): v for k, v in stats.items() if k.startswith(prefix)}
    calls = branch["calls"]
    if (
        branch["layers"] != count
        or branch["fallbacks"]
        or calls <= previous.get(prefix + "calls", 0)
        or calls % count
        or branch["rows"] % count
        or not calls <= branch["rows"] <= 16 * calls
        or not count <= branch["graphs"] <= branch["verify_calls"] <= calls
        or branch["first_checks"] != branch["graphs"]
        or branch["head_calls"] <= previous.get(prefix + "head_calls", 0)
        or not 1 <= branch["head_graphs"] <= branch["head_checked"] <= branch["head_calls"]
        or not branch["head_calls"] <= branch["head_rows"] <= 16 * branch["head_calls"]
        or (verify and (calls != branch["verify_calls"] or branch["head_calls"] != branch["head_checked"]))
    ):
        role = "draft" if draft else "target"
        raise RuntimeError(f"Incomplete {role} INT8 graph coverage on rank {rank}: {stats}")
    if routes and (
        branch.get("route_checks") != calls
        or branch.get("route_rows") != branch["rows"]
        or branch.get("route_audits") != branch["verify_calls"]
        or branch.get("route_graphs", 0) * count != branch["graphs"]
        or not 1 <= branch["route_graphs"] <= 16
    ):
        raise RuntimeError(f"Incomplete {prefix}INT8 route checks on rank {rank}: {stats}")


def _fixed_int8_coverage(stats, prior, prompt_rows, mtp):
    # Shapes count *actual* rows at each layer, not the capacity of a launch.
    if type(prompt_rows) is not int or not 3 <= prompt_rows <= 16:
        return False
    fields = {
        "calls",
        "rows",
        "verify_calls",
        "first_checks",
        "graphs",
        "layers",
        "fallbacks",
        "head_calls",
        "head_checked",
        "head_graphs",
        "head_rows",
        "route_checks",
        "route_audits",
        "route_graphs",
        "route_rows",
        "prompt_graphs",
        "prompt_replays",
        "prompt_tail_checks",
        "prompt_changes",
        "last_prompt",
    }
    roles = [("", 40), ("draft_", 1)] if mtp else [("", 40)]
    if stats.keys() != {prefix + key for prefix, _ in roles for key in fields | {"expert_shapes"}}:
        return False
    for prefix, layers in roles:
        branch = {key: stats[prefix + key] for key in fields}
        if any(
            type(v) is not int or v < 0 or (k != "last_prompt" and v < prior.get(prefix + k, 0))
            for k, v in branch.items()
        ):
            return False
        shapes = stats[prefix + "expert_shapes"]
        prev = prior.get(prefix + "expert_shapes", {})
        if (
            not isinstance(shapes, dict)
            or not prev.keys() <= shapes.keys()
            or any(
                k not in {str(n) for n in range(1, 17)}
                or type(c) is not int
                or c <= 0
                or c % layers
                or c < prev.get(k, 0)
                for k, c in shapes.items()
            )
        ):
            return False
        prompts = {k: c for k, c in shapes.items() if int(k) > 2}
        last_n = prior.get(prefix + "last_prompt")
        if (
            {k: c - prev.get(k, 0) for k, c in prompts.items() if c != prev.get(k, 0)} != {str(prompt_rows): layers}
            or (not mtp and "2" in shapes)
            or sum(shapes.values()) != branch["calls"]
            or sum(int(k) * c for k, c in shapes.items()) != branch["rows"]
            or branch["calls"] - prior.get(prefix + "calls", 0) < 2 * layers
            or branch["route_graphs"] != 1 + int("1" in shapes) + int("2" in shapes)
            or branch["prompt_graphs"] != layers
            or branch["prompt_replays"] != sum(prompts.values())
            or branch["prompt_tail_checks"] != sum(prompts.values()) - prompts.get("16", 0)
            or branch["last_prompt"] != prompt_rows
            or branch["prompt_changes"] - prior.get(prefix + "prompt_changes", 0)
            != int(last_n is not None and last_n != prompt_rows)
        ):
            return False
    return True


def _bridge_coverage(stats, prior, draft, verify, *, target_sites=39):
    # 39 delayed expert handoffs or 40 attention handoffs. The draft can execute
    # a different number of steps, so count its row shapes independently.
    sites = target_sites + int(draft)
    fields = ("calls", "rows", "draft_calls", "draft_rows", "graphs", "verify_calls", "sites", "prefills")
    if any(type(stats.get(k)) is not int or stats[k] < 0 for k in fields):
        return False
    if stats["sites"] != sites or stats["prefills"] - prior.get("prefills", 0) != sites:
        return False
    graphs = 0
    for which, count in (("target", target_sites), ("draft", int(draft))):

        def branch(report, k):
            d = report.get("draft_" + k, 0)
            return d if which == "draft" else report.get(k, 0) - d

        calls, rows = (branch(stats, k) for k in ("calls", "rows"))
        if not count:
            if calls or rows:
                return False
            continue
        delta = calls - branch(prior, "calls")
        added = rows - branch(prior, "rows")
        if calls % count or rows % count or delta <= 0 or not delta <= added <= 2 * delta:
            return False
        graphs += count * (1 + int(calls < rows < 2 * calls))
    return stats["graphs"] == graphs and stats["verify_calls"] == (stats["calls"] if verify else graphs)


def _attention_coverage(stats, baseline, prior, bridge, draft, prompt_rows):
    if not _bridge_coverage(stats, prior, draft, True, target_sites=40):
        return False
    fields = {
        "calls",
        "rows",
        "draft_calls",
        "draft_rows",
        "graphs",
        "verify_calls",
        "sites",
        "prefills",
        "prefill_rows",
        "handoffs",
        "native_checked",
        "gdn_calls",
        "qsa_calls",
    }
    if stats.keys() != fields | {"hc_fp16_max"} or any(
        type(stats[k]) is not int or stats[k] < prior.get(k, 0) for k in fields
    ):
        return False
    error = stats.get("hc_fp16_max")
    if (
        type(error) not in (int, float)
        or not math.isfinite(error)
        or error < prior.get("hc_fp16_max", 0)
        or stats.keys() != baseline.keys()
        or any(stats[k] != baseline[k] for k in stats.keys() - {"hc_fp16_max"})
    ):
        return False
    for field in ("calls", "rows"):
        d = "draft_" + field
        if stats[d] != bridge[d] or (stats[field] - stats[d]) * 39 != (bridge[field] - bridge[d]) * 40:
            return False
    target = (stats["calls"] - stats["draft_calls"]) // 40
    return (
        type(prompt_rows) is int
        and 3 <= prompt_rows <= 16
        and stats["prefill_rows"] - prior.get("prefill_rows", 0) == prompt_rows * stats["sites"]
        and stats["handoffs"] == stats["native_checked"] == stats["calls"]
        and stats["gdn_calls"] == 30 * target
        and stats["qsa_calls"] == 10 * target + stats["draft_calls"]
        and (draft or stats["rows"] == stats["calls"])
    )


def _fused_coverage(stats, baseline, prior, verify):
    # FP16 differences are local observations, not cross-rank counters.
    errors = {"bridge_fp16_max", "eager_fp16_max"}
    if any(not math.isfinite(stats.get(k, math.inf)) or stats[k] < 0 for k in errors):
        return False
    if stats.keys() != baseline.keys() or any(stats[k] != baseline[k] for k in stats.keys() - errors):
        return False
    outside = stats.get("eager_calls", 0)
    gates = stats.get("eager_gates", 0)
    return (
        type(outside) is int
        and type(gates) is int
        and prior.get("eager_gates", 0) < gates < outside
        and outside > prior.get("eager_calls", 0)
        and stats.get("native_checked") == stats["verify_calls"]
        and stats.get("eager_checked") == (outside if verify else 0)
    )


def _joined_coverage(stats, report, draft):
    reader = _joined_reader(report, draft)
    experts = report.get(reader)
    if not experts or stats.get("joined") != stats["calls"] or stats.get("handoff_checks") != stats["calls"]:
        return False
    # All target layers see the same decode rows, except layer zero keeps
    # its own graph before PLE. Each request also supplies a full prompt.
    prompts = stats["prefills"] // stats["sites"]
    target = stats["calls"] - stats["draft_calls"]
    if reader in _FIXED_INT8:
        # Count logical 1/2-row launches, never infer them from 16-row
        # capacity or equate target and proposal progress. Layer 0 feeds PLE.
        if (
            not _fixed_options(set(report), reader)
            or type(stats.get("route_preflights")) is not int
            or stats["route_preflights"] != stats["calls"]
            or type(stats.get("prompt_transitions")) is not int
            or stats["prompt_transitions"] != stats["prefills"]
        ):
            return False
        for prefix, sites in (("", 39), ("draft_", int(draft))):
            if not sites:
                continue
            shapes = experts.get(prefix + "expert_shapes")
            if not isinstance(shapes, dict):
                return False
            calls = stats["draft_calls"] if prefix else target
            rows = stats["draft_rows"] if prefix else stats["rows"] - stats["draft_rows"]
            for n, expected in (("1", 2 * calls - rows), ("2", rows - calls)):
                if shapes.get(n, 0) * sites != expected * (1 if prefix else 40):
                    return False
    elif "route_preflights" in stats or "prompt_transitions" in stats:
        return False
    return experts["calls"] == (prompts + target // 39) * 40 and experts.get("draft_calls", 0) == (
        prompts + stats["draft_calls"] if draft else 0
    )


def _draft_int8_coverage(stats, prior, report, prompt_rows):
    # Each request contributes one full prompt and an independent number of
    # draft decode calls. Never infer these counts from target progress.
    fields = ("prefills", "prefill_rows", "rows", "graphs", "route_snapshots", "replays", "eager_experts")
    if any(type(stats.get(k)) is not int for k in fields):
        return False
    experts = report["ri_int8_mtp_routes"]
    calls = stats["calls"]
    added = calls - prior.get("calls", 0)
    return (
        stats["prefills"] - prior.get("prefills", 0) == 1
        and type(prompt_rows) is int
        and 3 <= prompt_rows <= 16
        and stats["prefill_rows"] - prior.get("prefill_rows", 0) == prompt_rows
        and added <= stats["rows"] - prior.get("rows", 0) <= 2 * added
        and stats["route_snapshots"] == calls
        and stats["eager_experts"] == stats["replays"] == 2 * calls
        and experts.get("draft_calls") == calls + stats["prefills"]
        and experts.get("draft_rows") == stats["rows"] + stats["prefill_rows"]
        and stats["graphs"] < experts.get("draft_graphs", 0) <= stats["graphs"] + stats["prefills"]
    )


def _pair_reader(options, name):
    if name != "native_pair_int8":
        return options[name]
    return "ri_int8_mtp_routes" if "ri_int8_mtp_routes" in options else "ri_int8_routes"


def _drift_progress(stats, prior, prefixes):
    # Even a rank-local upstream difference is cumulative evidence. A later
    # request must not erase an earlier difference or fabricate progress.
    drift = stats.get("drift")
    added = stats["calls"] - prior.get("calls", 0)
    if not isinstance(drift, dict):
        return False
    for name, item in drift.items():
        last = prior.get("drift", {}).get(name, {})
        if not isinstance(item, dict) or set(item) != {"changed", "max_abs", "components"}:
            return False
        changed, maximum, components = item["changed"], item["max_abs"], item["components"]
        if (
            type(changed) is not int
            or type(maximum) not in (int, float)
            or not math.isfinite(maximum)
            or not isinstance(components, dict)
            or bool(changed) != bool(components)
            or maximum < last.get("max_abs", 0)
            or not last.get("components", {}).keys() <= components.keys()
        ):
            return False
        delta = changed - last.get("changed", 0)
        if not 0 <= delta <= added or (not delta and maximum != last.get("max_abs", 0)):
            return False
        if any(
            not isinstance(k, str)
            or not k.startswith(prefixes)
            or type(n) is not int
            or not 0 <= n - last.get("components", {}).get(k, 0) <= delta
            for k, n in components.items()
        ):
            return False
    return True


def _native_pair_coverage(stats, prior, reader, report, prompt_rows):
    counts = {
        "calls",
        "rows",
        "verify_calls",
        "prefills",
        "prefill_rows",
        "graphs",
        "remaps",
        "second_column",
        "replays",
        "internal_checks",
        "frozen",
        "state_checks",
        "route_snapshots",
        "routed_checks",
        "eager_experts",
        "isolation_checks",
        "injection_checks",
        "gdn_descriptors",
        "gdn_checked_segments",
        "gdn_eager_rows",
        "gdn_raw_checks",
        "hc_descriptors",
        "hc_replay_checks",
        "hc_ordinary_checks",
        "hc_eager_calls",
    }
    if set(stats) != counts | _NATIVE_ERRORS | {"drift"} or any(
        type(stats[k]) is not int or stats[k] < prior.get(k, 0) for k in counts
    ):
        return False
    if any(
        type(stats[k]) not in (int, float) or not math.isfinite(stats[k]) or stats[k] < prior.get(k, 0)
        for k in _NATIVE_ERRORS
    ):
        return False
    calls, rows = stats["calls"], stats["rows"]
    added = calls - prior.get("calls", 0)
    if not _drift_progress(stats, prior, ("4.", "5.")):
        return False
    # The original blocks still run, using these same target readers for
    # prompts too. Do not attribute the independent draft rows to this pair.
    experts = report[reader]
    return (
        type(prompt_rows) is int
        and 3 <= prompt_rows <= 16
        and stats["prefill_rows"] - prior.get("prefill_rows", 0) == prompt_rows
        and experts.get("rows") == 40 * (rows + stats["prefill_rows"])
        and 1 <= experts.get("route_graphs", 0) - stats["graphs"] <= stats["prefills"]
        and (reader != "ri_int8_routes" or (rows == calls and not stats["second_column"]))
        and added <= rows - prior.get("rows", 0) <= 2 * added
        and stats["second_column"] - prior.get("second_column", 0) <= added
        and stats["remaps"] - prior.get("remaps", 0) <= added
        and stats["isolation_checks"] == stats["gdn_checked_segments"] == 2 * calls
        and stats["injection_checks"] == stats["hc_eager_calls"] == stats["hc_replay_checks"] == 8 * calls
        and stats["hc_ordinary_checks"] == 4 * calls
        and stats["hc_descriptors"] == 4 * stats["graphs"]
        and stats["gdn_descriptors"] == 2 * (int(rows < 2 * calls) + 2 * int(rows > calls))
        and stats["gdn_raw_checks"] == stats["gdn_eager_rows"] == 4 * rows
    )


def _fused_tail_coverage(stats, baseline, prior, prompt_rows, *, attention=None):
    # Absolute errors are rank-local measurements. Every count is replicated.
    errors = {"max_abs_raw", "max_abs_prefix"}
    fields = {
        "calls",
        "rows",
        "verify_calls",
        "projections",
        "sites",
        "graphs",
        "remaps",
        "second_column",
        "prefills",
        "prefill_rows",
        "descriptors",
        "eager_rows",
        "eager_segments",
        "replays",
        "raw_checks",
    }
    if attention is not None:
        fields.update(("hc_checks", "hc_handoffs"))
    if set(stats) != fields | errors or any(
        type(stats[k]) is not int or stats[k] < 0 or stats[k] != baseline.get(k) for k in fields
    ):
        return False
    if any(
        type(stats[k]) not in (float, int) or not math.isfinite(stats[k]) or stats[k] < prior.get(k, 0)
        for k in errors
    ):
        return False
    calls, rows = stats["calls"], stats["rows"]
    if attention is not None and not (
        stats["hc_checks"] == 2 * calls
        and stats["hc_handoffs"] == calls == attention["gdn_calls"]
        and rows * 40 == (attention["rows"] - attention["draft_rows"]) * 30
        and stats["second_column"] % 30 == 0
    ):
        return False
    added = calls - prior.get("calls", 0)
    shapes = int(rows < 2 * calls) + int(rows > calls)
    return (
        type(prompt_rows) is int
        and 3 <= prompt_rows <= 16
        and stats["sites"] == stats["prefills"] - prior.get("prefills", 0) == 30
        and stats["prefill_rows"] - prior.get("prefill_rows", 0) == 30 * prompt_rows
        and added % 30 == rows % 30 == 0
        and added <= stats["rows"] - prior.get("rows", 0) <= 2 * added
        and 0 <= stats["second_column"] - prior.get("second_column", 0) <= added
        and 0 <= stats["remaps"] - prior.get("remaps", 0) <= added
        and stats["graphs"] == 30 * shapes
        and stats["descriptors"] == 30 * (int(rows < 2 * calls) + 2 * int(rows > calls))
        and stats["eager_segments"] == stats["verify_calls"] == stats["projections"] == calls
        and stats["eager_rows"] == rows
        and stats["replays"] == 2 * calls
        and stats["raw_checks"] == 2 * rows
    )


def validate_reports(
    replies, tp, options, verify, previous=None, *, prompt_rows=None, output_rows=None, metrics=None
):
    reports = dict(replies)
    if len(replies) != tp or set(reports) != set(range(tp)):
        raise RuntimeError("Incomplete acceleration reports from TP workers")
    if any(set(report) != set(options) for report in reports.values()):
        raise RuntimeError("Missing acceleration path in worker reports")
    if "ri_join_qsa" in options:
        if __package__:
            from .ri_qsa_bridge_910a import validate
        else:
            from ri_qsa_bridge_910a import validate
        src = options.get("ri_join_attention")
        if verify is not True or options["ri_join_qsa"] is not True or src not in options:
            raise RuntimeError("Expected verified joined QSA")
        validate(reports, previous, tp, options[src][0] == "mtp", prompt_rows, output_rows, metrics)
    if "ri_tbe_fa" in options:
        if __package__:
            from .ri_tbe_fa_910a import validate
        else:
            from ri_tbe_fa_910a import validate
        if set(options) != {"ri_tbe_fa"} or verify is not True:
            raise RuntimeError("Expected exclusive checked TBE replay")
        validate(reports, previous, options["ri_tbe_fa"], tp, prompt_rows, output_rows, metrics)
        return reports
    if "ri_warm" in options:
        if __package__:
            from .ri_warm_910a import validate
        else:
            from ri_warm_910a import validate
        draft = "ri_int8_mtp_routes" in options
        paths = _warm_options(options, verify, draft)
        # Reconstruct the first checked request from cumulative counters.
        # Never present timed replays as additional numerical comparisons.
        cold = validate(reports, previous, tp, options["ri_warm"], draft, prompt_rows, output_rows, metrics)
        _validate_paths(cold, tp, paths, True, None, prompt_rows, output_rows)
        return reports
    if "mtp_handoff" in options:
        if __package__:
            from .ri_mtp_handoff_910a import validate
        else:
            from ri_mtp_handoff_910a import validate
        if tp != 8 or verify is not True or set(options) != {"ri_int8_mtp_routes", "mtp_handoff"}:
            raise RuntimeError("Expected verified TP8 MTP handoff")
        validate(reports, previous, prompt_rows, output_rows, metrics)
        # Project the same snapshots into the two existing strict validators.
        # Neither path may claim the other path's reader counts or drift.
        for name, source in (("native_pair_int8", options["mtp_handoff"]), ("draft_int8", "ri_int8_mtp_routes")):
            paths = {"ri_int8_mtp_routes": options["ri_int8_mtp_routes"], name: source}
            current = _branch(reports, name)
            prior = _branch(previous, name) if previous else None
            _validate_paths(current, tp, paths, verify, prior, prompt_rows, output_rows)
        return reports
    return _validate_paths(reports, tp, options, verify, previous, prompt_rows, output_rows)


def _branch(reports, name):
    return {
        rank: {"ri_int8_mtp_routes": r["ri_int8_mtp_routes"], name: r["mtp_handoff"][name]}
        for rank, r in reports.items()
    }


def _validate_paths(reports, tp, options, verify, previous, prompt_rows, output_rows):
    tp4_counts = {}
    if _TP4_INT8 in options:
        if tp != 4 or len(options) != 1 or verify is not True:
            raise RuntimeError("Expected exactly one verified TP4 W8A8 path")
        if __package__:
            from .ri_int8_tp4_910a import checked_counts
        else:
            from ri_int8_tp4_910a import checked_counts
        devices = _tp4_devices()
        for rank, report in reports.items():
            prior = previous[rank][_TP4_INT8] if previous else {}
            tp4_counts[rank] = checked_counts(report[_TP4_INT8], rank, prior, output_rows, devices)
    for rank, report in reports.items():
        for name, stats in report.items():
            last = previous[rank][name]["calls"] if previous else 0
            calls = stats.get("calls")
            if (
                type(calls) is not int
                or calls <= last
                or stats.get("errors", 0)
                or stats.get("verify_mismatches", 0)
            ):
                raise RuntimeError(f"No successful {name} progress on rank {rank}: {stats}")
            if calls != reports[0][name]["calls"]:
                raise RuntimeError(f"Inconsistent {name} call counts across TP ranks")
            if name == "ri_join_attention":
                source = options[name]
                if (
                    verify is not True
                    or source not in ("ri_fused_bridge", "ri_joined_bridge")
                    or source not in report
                    or not _attention_coverage(
                        stats,
                        reports[0][name],
                        previous[rank][name] if previous else {},
                        report[source],
                        options[source][0] == "mtp",
                        prompt_rows,
                    )
                ):
                    raise RuntimeError(f"Incomplete attention/HC coverage on rank {rank}")
            if verify and name != "ri_gdn" and stats.get("verify_calls") != calls:
                raise RuntimeError(f"Unchecked {name} calls on rank {rank}: {stats}")
            if name in _BRIDGES:
                native = name != "ri_bridge"
                draft = (options[name][0] if native else options[name]) == "mtp"
                prior = previous[rank][name] if previous else {}
                if (
                    tp not in (4, 8)
                    or (draft and tp != 8)
                    or not _bridge_coverage(stats, prior, draft, verify)
                    or (not native and stats != reports[0][name])
                    or (native and not _fused_coverage(stats, reports[0][name], prior, verify))
                    or (name == "ri_joined_bridge" and (not verify or not _joined_coverage(stats, report, draft)))
                ):
                    raise RuntimeError(f"Incomplete expert/HC bridge coverage on rank {rank}: {stats}")
            if name == "stream_hc":
                shapes = stats.get("stream_shapes", 0)
                if (
                    not stats.get("single_stream")
                    or stats.get("sync") is not False
                    or stats.get("verify") != verify
                    or stats.get("fallbacks") != 0
                    or stats.get("attempts") != calls
                    or not 1 <= shapes <= calls
                    or shapes != reports[0][name]["stream_shapes"]
                    or stats.get("stream_checks") != (calls if verify else shapes)
                ):
                    raise RuntimeError(f"Incomplete single-stream HC coverage on rank {rank}: {stats}")
            if name in ("prefill_shapes", "segment_drift") and (
                verify or not _valid_observation(name, stats, reports[0][name], last)
            ):
                raise RuntimeError(f"Incomplete {name} observation on rank {rank}: {stats}")
            if name == "draft_int8" and (
                not verify
                or tp != 8
                or options[name] != "ri_int8_mtp_routes"
                or set(report) != {name, "ri_int8_mtp_routes"}
                or not _draft_int8_coverage(stats, previous[rank][name] if previous else {}, report, prompt_rows)
                or not _drift_progress(stats, previous[rank][name] if previous else {}, ("40.",))
                or not _valid_observation(name, stats, reports[0][name], last)
            ):
                raise RuntimeError(f"Incomplete INT8 draft suffix coverage on rank {rank}: {stats}")
            if name in ("ordered_segment", "draft_suffix") and (
                not verify
                or (name == "draft_suffix" and tp != 8)
                or stats["prefills"] <= (previous[rank][name]["prefills"] if previous else 0)
                or not _valid_observation(name, stats, reports[0][name], last)
            ):
                raise RuntimeError(f"Incomplete {name.replace('_', ' ')} coverage on rank {rank}: {stats}")
            if name == "ri_experts" and (stats["layers"] < 40 or stats["first_checks"] != stats["graphs"]):
                raise RuntimeError(f"Incomplete expert graph coverage on rank {rank}: {stats}")
            if name == "ri_prompt":
                shapes = stats["shapes"]
                if (
                    calls - last != 30
                    or stats["sites"] != 30
                    or stats["graphs"] != 1
                    or stats["padded_rows"] != calls * 16
                    or not isinstance(shapes, dict)
                    or any(
                        key not in {str(i) for i in range(2, 17)} or type(v) is not int or v <= 0 or v % 30
                        for key, v in shapes.items()
                    )
                    or sum(shapes.values()) != calls
                    or sum(int(k) * v for k, v in shapes.items()) != stats["rows"]
                    or stats["verify_calls"] != (calls if verify else len(shapes))
                    or stats != reports[0][name]
                ):
                    raise RuntimeError(f"Incomplete GDN prompt coverage on rank {rank}: {stats}")
            if name == "native_pair_int8" and (
                verify is not True
                or tp != 8
                or _pair_reader(options, name) not in report
                or not _native_pair_coverage(
                    stats,
                    previous[rank][name] if previous else {},
                    _pair_reader(options, name),
                    report,
                    prompt_rows,
                )
            ):
                raise RuntimeError(f"Incomplete native pair coverage on rank {rank}: {stats}")
            if (name == "segment" or name in _PAIR_COUNTS) and (
                not verify
                or not 1 <= stats["graphs"] <= min(calls, 2)
                or not calls <= stats["rows"] <= 2 * calls
                or not 0 <= stats["second_column"] <= calls
                or not 0 <= stats["remaps"] < calls
                or stats["prefills"] <= (previous[rank][name]["prefills"] if previous else 0)
                or (
                    not _valid_observation(name, stats, reports[0][name], last)
                    if name in _ORDERED_PAIRS
                    else stats != reports[0][name]
                )
            ):
                raise RuntimeError(f"Incomplete two-block segment coverage on rank {rank}: {stats}")
            if name in _PAIR_COUNTS and (
                tp not in (4, 8)
                or stats["graphs"] != 1 + int(calls < stats["rows"] < 2 * calls)
                or stats["prefills"] - (previous[rank][name]["prefills"] if previous else 0) != 1
                or stats.get("frozen") != _PAIR_COUNTS[name][0] * calls
                or stats.get("replays") != 2 * calls
                or stats.get("internal_checks") != _PAIR_COUNTS[name][1] * calls
                or stats.get("state_checks") != 4 * stats["rows"]
            ):
                raise RuntimeError(f"Incomplete live-input comparison on rank {rank}: {stats}")
            if name in _INT8_PAIRS:
                reader = _pair_reader(options, name)
                if (
                    tp != 8
                    or reader not in ("ri_int8_routes", "ri_int8_mtp_routes")
                    or set(report) != {name, reader}
                    or stats.get("route_snapshots") != 2 * calls
                    or stats.get("routed_checks") != 4 * calls
                    or (name in _ORDERED_PAIRS and stats.get("eager_experts") != 4 * calls)
                    or report[reader]["calls"] != 40 * (calls + stats["prefills"])
                ):
                    raise RuntimeError(f"Incomplete INT8 pair comparison on rank {rank}: {stats}")
            if name in _INT8:
                prior = previous[rank][name] if previous else {}
                if name == _TP4_INT8:
                    stats = tp4_counts[rank]
                    if stats != tp4_counts[0]:
                        raise RuntimeError(f"Inconsistent TP4 INT8 coverage on rank {rank}")
                elif tp != 8 or stats != reports[0][name]:
                    raise RuntimeError(f"Inconsistent TP8 INT8 coverage on rank {rank}: {stats}")
                if name in _FIXED_INT8 and (
                    verify is not True
                    or not _fixed_int8_coverage(stats, prior, prompt_rows, _FIXED_INT8[name])
                    or not _fixed_options(set(report), name)
                    or (
                        "ri_prompt" in report
                        and report["ri_prompt"].get("shapes")
                        != {k: c // 40 * 30 for k, c in stats["expert_shapes"].items() if int(k) > 2}
                    )
                ):
                    raise RuntimeError(f"Incomplete fixed INT8 prompt coverage on rank {rank}: {stats}")
                routes = name.endswith("_routes")
                _check_int8(stats, prior, verify, rank, routes=routes)
                if name.removesuffix("_routes") == "ri_int8_mtp" or _FIXED_INT8.get(name):
                    if "draft_calls" not in stats:
                        raise RuntimeError(f"Missing INT8 draft coverage on rank {rank}")
                    _check_int8(stats, prior, verify, rank, draft=True, routes=routes)
            if name == "ri_fused_gdn_tail" and (
                verify is not True
                or tp != 8
                or (len(options) != 1 and "ri_join_attention" not in report)
                or not _fused_tail_coverage(
                    stats,
                    reports[0][name],
                    previous[rank][name] if previous else {},
                    prompt_rows,
                    attention=report.get("ri_join_attention"),
                )
            ):
                raise RuntimeError(f"Incomplete fused GDN tail coverage on rank {rank}: {stats}")
            if name in ("ri_pages", "ri_gdn_tail") and (
                stats["sites"] != 30
                or not 30 <= stats["graphs"] <= 60
                or not stats["graphs"] <= stats["verify_calls"] <= calls
                or not calls <= stats["rows"] <= 2 * calls
                or not 0 <= stats["second_column"] <= calls
                or not 0 <= stats["remaps"] <= calls
                or stats != reports[0][name]
            ):
                raise RuntimeError(f"Incomplete or inconsistent GDN page coverage on rank {rank}: {stats}")
            if name == "ri_gdn_tail":
                prior = previous[rank][name] if previous else {}
                if (
                    stats["projections"] != calls
                    or stats["prefills"] - prior.get("prefills", 0) != 30
                    or (calls - last) % 30
                    or stats["rows"] % 30
                    or stats["graphs"] != (60 if calls < stats["rows"] < 2 * calls else 30)
                    or stats["verify_calls"] != (calls if verify else stats["graphs"])
                ):
                    raise RuntimeError(f"Incomplete GDN tail coverage on rank {rank}: {stats}")
            if name == "ri_projection":
                draft = options[name] == "mtp"
                if (
                    stats["sites"] != 40 + draft
                    or bool(stats["draft_calls"]) != draft
                    or stats["verify_calls"] < stats["graphs"]
                    or stats != reports[0][name]
                ):
                    raise RuntimeError(f"Incomplete or inconsistent TP projection coverage on rank {rank}: {stats}")
            if name == "ri_gdn":
                if stats["sites"] != 30 or stats["checked"] < (calls if verify else len(stats["shapes"])):
                    raise RuntimeError(f"Incomplete GDN graph coverage on rank {rank}: {stats}")
                if stats != reports[0][name]:
                    raise RuntimeError("Inconsistent GDN replay counts across TP ranks")
    return reports


def _attach_ri(stack, model, verify):
    from vllm_ascend.attention import gdn_910a
    from ri_decode_910a import LiveGdn

    layers = [b.linear_attn for b in model.model.layers if getattr(b, "linear_attn", None) is not None]
    if len(layers) != 30 or len({id(layer) for layer in layers}) != 30:
        raise ValueError("Expected 30 individual Qwen4 GDN layers")
    graph = LiveGdn(gdn_910a, verify)
    stack.callback(graph.close)
    for layer in layers:
        if hasattr(layer, "_ri_recurrent_910a"):
            raise RuntimeError("GDN replay already installed")
        layer._ri_recurrent_910a = partial(graph, layer)
        stack.callback(delattr, layer, "_ri_recurrent_910a")
    return graph


def _attach_qsa(stack, model, verify, directory=None):
    from vllm_ascend.models.qwen4_exp import qsa_910a
    from ri_qsa_910a import attach

    layers = [b.self_attn for b in model.model.layers if getattr(b, "self_attn", None) is not None]
    if len(layers) != 10 or len({id(layer) for layer in layers}) != 10:
        raise ValueError("Expected ten individual Qwen4 QSA layers")
    kernel = None
    if directory is not None:
        from tbe_fa_910a import MaskedFA

        kernel = MaskedFA(directory, layers[0].num_heads, layers[0].q_norm.weight.device)
    return attach(stack, qsa_910a, verify, kernel=kernel)


class FastWorker:
    """vLLM extension; all lifecycle methods execute inside each rank."""

    def install_fast_910a(self, options, verify):
        if getattr(self, "_fast_stack", None) is not None:
            raise RuntimeError("910A acceleration is already installed")
        warm = None
        if "ri_warm" in options:
            warm = options["ri_warm"]
            options = _warm_options(options, verify, self.model_runner.speculator is not None)
            verify = True  # no switch until the driver accepts all eight reports
        groups = (
            {"hc", "stream_hc", *_BRIDGES},
            {"ri_gdn", "gdn", "ri_pages", "ri_gdn_tail"},
            {"ri_gdn_tail", "ri_projection"},
            {"ri_qsa", "tbe_fa", "ri_join_qsa"},
            {"ri_experts", "moe", *_INT8},
        )
        if not options or any(len(group & options.keys()) > 1 for group in groups):
            raise ValueError("Missing or conflicting 910A execution options")
        if "ri_tbe_fa" in options and (len(options) != 1 or verify is not True):
            raise ValueError("Use recorded TBE alone with --check-fast")
        if _TP4_INT8 in options and len(options) != 1:
            raise ValueError("TP4 W8A8 is an exclusive AR check")
        if "ri_join_qsa" in options and "ri_join_attention" not in options:
            raise ValueError("Missing attention bridge for joined QSA")
        if "ri_join_attention" in options:
            _attention_options(options, verify, self.model_runner.speculator is not None)
        for name in _FIXED_INT8.keys() & options.keys():
            from pathlib import Path

            paths = options[name]
            if (
                verify is not True
                or not _fixed_options(set(options), name)
                or ("ri_prompt" in options and options["ri_prompt"] is not True)
                or not isinstance(paths, (tuple, list))
                or len(paths) != 2
                or not all(isinstance(p, str) and p.endswith(".so") for p in paths)
                # Run local TP4 path checks inside the preflight vote.
                or (
                    name != _TP4_INT8
                    and (not all(Path(p).is_file() for p in paths) or Path(paths[0]).samefile(paths[1]))
                )
            ):
                raise ValueError("Fixed INT8 prompts require verification and two distinct local libraries")
        chain = {"ri_fused_gdn_tail", "ri_join_attention"} <= options.keys()
        if "ri_fused_gdn_tail" in options:
            if verify is not True or (not chain and len(options) != 1):
                raise ValueError("The fused GDN tail requires exclusive verified execution")
            page_path, gdn_path = _tail_paths(options["ri_fused_gdn_tail"])
        if "ri_joined_bridge" in options:
            mode = options["ri_joined_bridge"][0]
            required = _joined_reader(options, mode == "mtp")
            if required not in options or not verify:
                raise ValueError("Joined bridge requires matching INT8 device routes and --check-fast")
        if {"segment", "pair_cuts", "ordered_segment", "draft_suffix"} & options.keys() and (
            len(options) != 1 or not verify
        ):
            raise ValueError("The segment check must run alone with verification enabled")
        if "draft_int8" in options and (
            not verify
            or options["draft_int8"] != "ri_int8_mtp_routes"
            or set(options) != {"draft_int8", "ri_int8_mtp_routes"}
        ):
            raise ValueError("The INT8 draft suffix requires only verified MTP device routes")
        if "mtp_handoff" in options:
            if verify is not True or set(options) != {"mtp_handoff", "ri_int8_mtp_routes"}:
                raise ValueError("The MTP handoff requires only verified MTP device routes")
            handoff_libs = _native_paths(options["mtp_handoff"], options["ri_int8_mtp_routes"])
        for name in _INT8_PAIRS & options.keys():
            reader = _pair_reader(options, name)
            if (
                verify is not True
                or reader not in ("ri_int8_routes", "ri_int8_mtp_routes")
                or set(options) != {name, reader}
            ):
                raise ValueError("The INT8 pair requires only matching verified device routes")
            if name == "native_pair_int8":
                pair_libs = _native_paths(options[name], options[reader])
        observe = {"segment_drift", "prefill_shapes"}
        if observe & options.keys() and (verify or not options.keys() <= observe):
            raise ValueError("Use read-only drift observations without accelerator hooks")
        if {"ri_prompt", "gdn"} <= options.keys():
            raise ValueError("The prompt graph conflicts with fused GDN")
        import torch_npu

        if _TP4_INT8 not in options and (
            os.environ.get("TASK_QUEUE_ENABLE") != "0" or torch_npu.npu.get_soc_version() != 102
        ):
            raise RuntimeError("Explicit execution requires a 910A worker with TASK_QUEUE_ENABLE=0")
        ops = {}
        with ExitStack() as stack:
            # Destroy dependent recordings before closing their INT8 readers,
            # regardless of the order of options received over RPC.
            if "mtp_handoff" in options:
                from ri_mtp_handoff_910a import install

                ops = install(stack, self.model_runner, options["ri_int8_mtp_routes"], handoff_libs)
            dependents = {"ri_joined_bridge", "draft_int8", *_INT8_PAIRS}
            # The combined tail and attention bridge must be attached together
            # after their owner. No competing projection hook or second group.
            remaining = (
                name
                for name in options
                if name not in ops and name != "ri_join_qsa" and not (chain and name == "ri_fused_gdn_tail")
            )
            for name in sorted(
                remaining, key=lambda key: 2 if key == "ri_join_attention" else int(key in dependents)
            ):
                path = options[name]
                if name == "ri_gdn":
                    ops[name] = _attach_ri(stack, self.model_runner.get_model(), verify)
                elif name in _INT8_PAIRS:
                    from ri_segment_910a import attach

                    reader = _pair_reader(options, name)
                    live = ops[reader]
                    target = live.target if reader == "ri_int8_mtp_routes" else live
                    mode = {"ordered": True} if name in _ORDERED_PAIRS else {"cuts": True}
                    if name == "native_pair_int8":
                        mode["fused_pair"] = pair_libs
                    ops[name] = attach(stack, self.model_runner, live_int8=target, **mode)
                elif name in ("segment", "segment_drift", "ordered_segment", "pair_cuts"):
                    from ri_segment_910a import attach

                    ops[name] = attach(
                        stack,
                        self.model_runner,
                        observe=name == "segment_drift",
                        ordered=name == "ordered_segment",
                        cuts=name == "pair_cuts",
                    )
                elif name in ("draft_suffix", "draft_int8"):
                    from ri_draft_910a import attach

                    kwargs = {"live_int8": ops[path].draft} if name == "draft_int8" else {}
                    ops[name] = attach(stack, self.model_runner, **kwargs)
                elif name == "prefill_shapes":
                    from ri_prefill_910a import attach

                    ops[name] = attach(stack, self.model_runner)
                elif name == "ri_prompt":
                    from ri_prompt_910a import attach

                    ops[name] = attach(stack, self.model_runner, verify)
                elif name in ("ri_gdn_tail", "ri_fused_gdn_tail"):
                    from ri_gdn_tail_910a import attach

                    if name == "ri_fused_gdn_tail":
                        ops[name] = attach(stack, self.model_runner, page_path, verify, fused_path=gdn_path)
                    else:
                        ops[name] = attach(stack, self.model_runner, path, verify)
                elif name == "ri_pages":
                    from ri_pages_910a import attach

                    ops[name] = attach(stack, self.model_runner.get_model(), path, verify)
                elif name == _TP4_INT8:
                    from ri_int8_tp4_910a import attach

                    ops[name] = attach(stack, self.model_runner, *path, verify, rank=self.rank)
                elif name in _INT8:
                    mtp = name.removesuffix("_routes") == "ri_int8_mtp" or _FIXED_INT8.get(name)
                    installer = "attach_mtp" if mtp else "attach"
                    install = getattr(importlib.import_module("ri_int8_910a"), installer)
                    kwargs = {"device_routes": True} if name.endswith("_routes") else {}
                    if name in _FIXED_INT8:
                        kwargs["fixed_prompt"] = True
                    ops[name] = install(stack, self.model_runner, *path, verify, **kwargs)
                elif name == "ri_projection":
                    from ri_projection_910a import attach

                    ops[name] = attach(stack, self.model_runner, verify)
                elif name == "ri_join_attention" and chain:
                    from ri_gdn_attention_910a import attach

                    ops[name], ops["ri_fused_gdn_tail"] = attach(
                        stack, self.model_runner, ops[path], (page_path, gdn_path)
                    )
                elif name == "ri_join_attention":
                    from ri_attention_bridge_910a import attach

                    ops[name] = attach(stack, self.model_runner, ops[path])
                elif name in _BRIDGES:
                    mode, *libs = path if name != "ri_bridge" else (path,)
                    if mode != ("mtp" if self.model_runner.speculator is not None else "ar"):
                        raise ValueError("Expert/HC bridge mode does not match the worker")
                    if name == "ri_joined_bridge":
                        libs.append(ops[required])
                    module = importlib.import_module(name + "_910a")
                    ops[name] = module.attach(stack, self.model_runner, verify, *libs)
                elif name == "ri_tbe_fa":
                    if __package__:
                        from .ri_tbe_fa_910a import install
                    else:
                        from ri_tbe_fa_910a import install
                    ops[name] = install(stack, self.model_runner, path)
                elif name in ("ri_qsa", "tbe_fa"):
                    ops[name] = _attach_qsa(stack, self.model_runner.get_model(), verify, options.get("tbe_fa"))
                elif name == "stream_hc":
                    op = importlib.import_module(_LIBRARIES["hc"])
                    op.install(path, verify=verify, sync=False, single_stream=True)
                    stack.callback(op.uninstall)
                    ops[name] = op
                else:
                    op = importlib.import_module("ri_experts_910a" if name == "ri_experts" else _LIBRARIES[name])
                    op.install(path, verify=verify)
                    stack.callback(op.uninstall)
                    ops[name] = op
            if "ri_join_qsa" in options:
                if __package__:
                    from .ri_qsa_bridge_910a import attach
                else:
                    from ri_qsa_bridge_910a import attach
                ops["ri_join_qsa"] = attach(stack, ops["ri_join_attention"])
            if warm is not None:
                if __package__:
                    from .ri_warm_910a import Warm
                else:
                    from ri_warm_910a import Warm
                ops["ri_warm"] = Warm(stack, ops, warm, self.model_runner.speculator is not None)
            self._fast_ops = ops
            self._fast_stack = stack.pop_all()
        return self.rank

    def fast_stats_910a(self, *request):
        if "mtp_handoff" in self._fast_ops:
            joint = self._fast_ops["mtp_handoff"].finish(*request)
            return self.rank, {
                "mtp_handoff": joint,
                "ri_int8_mtp_routes": self._fast_ops["ri_int8_mtp_routes"].stats(),
            }
        if request:
            raise ValueError("Request evidence is only for the MTP handoff")
        return self.rank, {name: op.stats() for name, op in self._fast_ops.items()}

    def arm_ri_reuse_910a(self, request):
        warm = (getattr(self, "_fast_ops", None) or {}).get("ri_warm")
        if warm is None:
            raise RuntimeError("No qualified joined replay session")
        warm.arm(request)
        return self.rank

    def release_fast_910a(self):
        stack = getattr(self, "_fast_stack", None)
        if stack is not None:
            stack.close()
            self._fast_stack = self._fast_ops = None
        return self.rank

    def destroy_worker_extension(self):
        self.release_fast_910a()
