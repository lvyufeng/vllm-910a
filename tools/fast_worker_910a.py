# SPDX-License-Identifier: Apache-2.0
"""Opt-in, isolated 910A acceleration. No hooks are installed during import."""

import importlib
import os
from contextlib import ExitStack, contextmanager
from functools import partial


_LIBRARIES = {
    "hc": "vllm_ascend.models.qwen4_exp.fused_hc_910a",
    "gdn": "vllm_ascend.attention.fused_gdn_910a",
    "moe": "vllm_ascend.ops.fused_moe.fused_fp16_910a",
}


def add_options(parser):
    group = parser.add_argument_group("experimental 910A execution (no defaults changed)")
    for key in _LIBRARIES:
        group.add_argument(f"--fused-{key}", metavar="DSO", help=f"Trusted local {key.upper()} library")
    group.add_argument("--ri-gdn", action="store_true", help="Replay live GDN spans on private model-RI workspaces")
    group.add_argument("--ri-pages", metavar="DSO", help="Read and update physical GDN pages inside model-RI")
    group.add_argument(
        "--ri-int8",
        nargs=2,
        metavar=("EXPERT_DSO", "HEAD_DSO"),
        help="Replay both target W8A8 experts and vocabulary projection on TP8 AR",
    )
    group.add_argument("--ri-experts", metavar="DSO", help="Replay FP16 expert kernels on one- and two-row batches")
    group.add_argument(
        "--ri-projection", action="store_true", help="Record attention output GEMM with a private HCCL sum"
    )
    attention = group.add_mutually_exclusive_group()
    attention.add_argument(
        "--ri-qsa", action="store_true", help="Use a fixed-width masked QSA graph for short dense prefixes"
    )
    attention.add_argument("--tbe-fa", metavar="DIR", help="Trusted build of masked TBE attention for this TP size")
    group.add_argument(
        "--check-fast", action="store_true", help="Compare accelerated and eager execution on the same inputs"
    )


def configuration(args):
    from pathlib import Path

    options = {k: getattr(args, f"fused_{k}") for k in _LIBRARIES if getattr(args, f"fused_{k}") is not None}
    if args.ri_pages is not None:
        if "gdn" in options or args.ri_gdn:
            raise ValueError("--ri-pages cannot be combined with other GDN implementations")
        options["ri_pages"] = args.ri_pages
    if args.ri_experts is not None:
        if "moe" in options:
            raise ValueError("--ri-experts and --fused-moe are alternative expert implementations")
        options["ri_experts"] = args.ri_experts
    if not (
        options
        or args.ri_gdn
        or args.ri_qsa
        or args.ri_projection
        or args.tbe_fa is not None
        or args.ri_int8 is not None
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
        raise ValueError("FP16 accelerated MTP requires TP8")
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise ValueError("Set TASK_QUEUE_ENABLE=0 before initializing torch-npu")
    if args.ri_gdn and "gdn" in options:
        raise ValueError("--ri-gdn and --fused-gdn are alternative state transitions")
    for k, v in options.items():
        p = Path(v)
        if p.suffix != ".so" or not p.is_file():
            option = "--" + k.replace("_", "-") if k.startswith("ri_") else f"--fused-{k}"
            raise ValueError(f"{option} requires a trusted local .so file")
        options[k] = str(p.resolve())
    if args.ri_gdn:
        options["ri_gdn"] = True
    if args.ri_int8 is not None:
        prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
        if (
            args.mtp
            or args.max_num_batched_tokens > 16
            or not all(1 <= len(prompt) <= args.max_num_batched_tokens for prompt in prompts)
        ):
            raise ValueError("Use AR with unchunked prompts of 1..16 tokens and a batch budget <=16")
        if args.tp_size != 8 or "moe" in options or "ri_experts" in options:
            raise ValueError("--ri-int8 requires TP8 AR without FP16 expert hooks")
        expert, head = map(Path, args.ri_int8)
        if any(p.suffix != ".so" or not p.is_file() for p in (expert, head)) or expert.samefile(head):
            raise ValueError("--ri-int8 requires two distinct trusted local .so files (experts, head)")
        options["ri_int8"] = (str(expert.resolve()), str(head.resolve()))
    if args.ri_qsa:
        options["ri_qsa"] = True
    if args.ri_projection:
        options["ri_projection"] = "mtp" if args.mtp else "ar"
    if args.tbe_fa is not None:
        if not args.tbe_fa or not Path(args.tbe_fa).is_dir():
            raise ValueError("--tbe-fa requires a trusted local build directory")
        options["tbe_fa"] = str(Path(args.tbe_fa).resolve())
    return options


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


def validate_reports(replies, tp, options, verify, previous=None):
    reports = dict(replies)
    if len(replies) != tp or set(reports) != set(range(tp)):
        raise RuntimeError("Incomplete acceleration reports from TP workers")
    if any(set(report) != set(options) for report in reports.values()):
        raise RuntimeError("Missing acceleration path in worker reports")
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
            if verify and name != "ri_gdn" and stats.get("verify_calls") != calls:
                raise RuntimeError(f"Unchecked {name} calls on rank {rank}: {stats}")
            if name == "ri_experts" and (stats["layers"] < 40 or stats["first_checks"] != stats["graphs"]):
                raise RuntimeError(f"Incomplete expert graph coverage on rank {rank}: {stats}")
            if name == "ri_int8":
                prior_head = previous[rank][name]["head_calls"] if previous else 0
                if (
                    tp != 8
                    or stats["layers"] != 40
                    or stats["fallbacks"]
                    or calls % 40
                    or stats["rows"] % 40
                    or not calls <= stats["rows"] <= 16 * calls
                    or not 40 <= stats["graphs"] <= stats["verify_calls"] <= calls
                    or stats["first_checks"] != stats["graphs"]
                    or stats["head_calls"] <= prior_head
                    or not 1 <= stats["head_graphs"] <= stats["head_checked"] <= stats["head_calls"]
                    or not stats["head_calls"] <= stats["head_rows"] <= 16 * stats["head_calls"]
                    or (verify and stats["head_calls"] != stats["head_checked"])
                    or stats != reports[0][name]
                ):
                    raise RuntimeError(f"Incomplete target INT8 graph coverage on rank {rank}: {stats}")
            if name == "ri_pages" and (
                stats["sites"] != 30
                or not 30 <= stats["graphs"] <= 60
                or not stats["graphs"] <= stats["verify_calls"] <= calls
                or not calls <= stats["rows"] <= 2 * calls
                or not 0 <= stats["second_column"] <= calls
                or not 0 <= stats["remaps"] <= calls
                or stats != reports[0][name]
            ):
                raise RuntimeError(f"Incomplete or inconsistent GDN page coverage on rank {rank}: {stats}")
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
        groups = ({"ri_gdn", "gdn", "ri_pages"}, {"ri_qsa", "tbe_fa"}, {"ri_experts", "moe", "ri_int8"})
        if not options or any(len(group & options.keys()) > 1 for group in groups):
            raise ValueError("Missing or conflicting 910A execution options")
        import torch_npu

        if os.environ.get("TASK_QUEUE_ENABLE") != "0" or torch_npu.npu.get_soc_version() != 102:
            raise RuntimeError("Explicit execution requires a 910A worker with TASK_QUEUE_ENABLE=0")
        ops = {}
        with ExitStack() as stack:
            for name, path in options.items():
                if name == "ri_gdn":
                    ops[name] = _attach_ri(stack, self.model_runner.get_model(), verify)
                elif name == "ri_pages":
                    from ri_pages_910a import attach

                    ops[name] = attach(stack, self.model_runner.get_model(), path, verify)
                elif name == "ri_int8":
                    from ri_int8_910a import attach

                    ops[name] = attach(stack, self.model_runner, *path, verify)
                elif name == "ri_projection":
                    from ri_projection_910a import attach

                    ops[name] = attach(stack, self.model_runner, verify)
                elif name in ("ri_qsa", "tbe_fa"):
                    ops[name] = _attach_qsa(stack, self.model_runner.get_model(), verify, options.get("tbe_fa"))
                else:
                    op = importlib.import_module("ri_experts_910a" if name == "ri_experts" else _LIBRARIES[name])
                    op.install(path, verify=verify)
                    stack.callback(op.uninstall)
                    ops[name] = op
            self._fast_ops = ops
            self._fast_stack = stack.pop_all()
        return self.rank

    def fast_stats_910a(self):
        return self.rank, {name: op.stats() for name, op in self._fast_ops.items()}

    def release_fast_910a(self):
        stack = getattr(self, "_fast_stack", None)
        if stack is not None:
            stack.close()
            self._fast_stack = self._fast_ops = None
        return self.rank

    def destroy_worker_extension(self):
        self.release_fast_910a()
