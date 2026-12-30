# SPDX-License-Identifier: Apache-2.0
"""TP8 delta-rule recording and its synthetic ordered W8A8 pair control.

The same kernel has two host entry points. Eager runs use the existing
controller, while RI retains separate descriptors and state columns. No
request, page pointer or callback is passed to the native recording.
"""

import ctypes as ct
import os
from contextlib import contextmanager
from functools import partial

import torch

if __package__:
    from . import ri_ordered_pair_910a as ordered
else:
    import ri_ordered_pair_910a as ordered


_PARAMS = (1, 4, 128, 128)
_STATE = (4, 128, 128)
_VECTOR = (1, 4, 128)
# Fixed, small synthetic inputs only. This is not a model error budget.
MAX_ABS = 2e-5


def load(gdn, path):
    import torch_npu
    from vllm_ascend.attention import fused_gdn_910a as fused

    if (
        os.environ.get("TASK_QUEUE_ENABLE") != "0"
        or torch_npu.npu.get_soc_version() != 102
        or torch.npu.is_current_stream_capturing()
        or gdn._fused_ssm is not None
    ):
        raise RuntimeError("Expected an idle 910A probe with TASK_QUEUE_ENABLE=0")
    backend = fused._load_backend(fused._resolve_library(path))
    _bind(backend._lib)
    return Driver(gdn, fused, backend, backend._lib)


def _bind(lib):
    lib.gdn_tp8_bytes.argtypes = []
    lib.gdn_tp8_bytes.restype = ct.c_size_t
    lib.gdn_tp8_record.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_void_p]
    lib.gdn_tp8_record.restype = ct.c_int


class Driver:
    def __init__(self, gdn, fused, backend, lib):
        self.gdn, self.fused, self.lib = gdn, fused, lib
        self.live = fused._Controller(backend)
        self.eager = fused._Controller(backend)
        self.max_abs_raw = self.max_abs_prefix = 0.0
        if fused._choose_launch_blocks(4, 128) != (32, 16):
            raise RuntimeError("Unexpected TP8 GDN grid")

    def _checked(self, state, q, k, v, decay, beta, store_prefix, *, agree):
        # Use the existing independent torch recurrence and check every FP32
        # prefix *before* the synthetic live path can publish to its own pages.
        errors = []
        try:
            if not callable(store_prefix):
                raise ValueError("Expected k=1 GDN prefix storage")
            result, (final, raw, columns) = self.fused._compare_pair(
                self.live,
                self.gdn,
                state,
                q,
                k,
                v,
                decay,
                beta,
                record_steps=True,
                atol=MAX_ABS,
                rtol=0.0,
                commit=True,
            )
            if not result["passed"] or len(columns) != len(raw):
                errors.append(f"Fused GDN differs from the FP32 rule: {result}")
        except (RuntimeError, ValueError, self.fused._Unsupported) as exc:
            errors.append(str(exc))
        # All ranks either publish the synthetic prefix or stop before the
        # live attention all-reduce. Never silently fall back on a single rank.
        failed = agree(errors)
        if failed or errors:
            raise RuntimeError(f"GDN pre-commit check failed: {failed or errors}")
        self.live_raw = raw.detach().to("cpu", copy=True)
        self.max_abs_raw = max(self.max_abs_raw, result["max_abs_output"])
        self.max_abs_prefix = max(self.max_abs_prefix, result["max_abs_store"])
        state.copy_(final)
        for i, column in enumerate(columns):
            store_prefix(i, column)
        return raw

    @contextmanager
    def synthetic_reference(self, agree):
        # Isolated single-threaded probe only. Never install in a vLLM worker.
        if self.gdn._fused_ssm is not None:
            raise ValueError("Existing GDN hook")
        hook = partial(self._checked, agree=agree)
        self.gdn._fused_ssm = hook
        try:
            yield
        finally:
            if self.gdn._fused_ssm is hook:
                self.gdn._fused_ssm = None


class _Step:
    """One independent single-token launch. No tensor is a slice of a live page."""

    def __init__(self, lib, source):
        size = lib.gdn_tp8_bytes()
        if not 0 < size <= 4096:
            raise RuntimeError("Invalid fused GDN recording descriptor size")
        self.lib = lib
        self.warmup, self.capture = ct.create_string_buffer(size), ct.create_string_buffer(size)
        self.device = source.device
        self.q, self.k, self.v = (source.new_empty(_VECTOR) for _ in range(3))
        # Four valid gates; DataCopy reads a complete 32-byte block.
        self.decay, self.beta = source.new_empty(8), source.new_empty(8)
        self.source, self.column, self.raw = source, source.new_empty(_STATE), source.new_empty(_VECTOR)
        self.params = torch.tensor(_PARAMS, device=self.device, dtype=torch.int32)
        self.args = self.buffers()
        self.pointers = (ct.c_void_p * 9)(*(t.data_ptr() for t in self.args))
        self.check_storage()

    def buffers(self):
        return self.q, self.k, self.v, self.decay, self.beta, self.source, self.column, self.raw, self.params

    def check_storage(self):
        shapes = (_VECTOR, _VECTOR, _VECTOR, (8,), (8,), _STATE, _STATE, _VECTOR, (4,))
        for i, (t, original, ptr, shape) in enumerate(
            zip(self.buffers(), self.args, self.pointers, shapes, strict=True)
        ):
            if (
                t is not original
                or t.data_ptr() != ptr
                or ptr % 32
                or t.device != self.device
                or t.shape != shape
                or t.dtype != (torch.int32 if i == 8 else torch.float32)
                or not t.is_contiguous()
                or t.storage_offset()
            ):
                raise RuntimeError("Invalid or rebound GDN recording operand")
        if len(set(self.pointers)) != 9 or tuple(self.params.cpu().tolist()) != _PARAMS:
            raise RuntimeError("Invalid GDN pointer table or shape parameters")
        if self.device.type == "npu":
            import torch_npu

            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in self.args):
                raise ValueError("Expected dense GDN recording buffers")

    def submit(self, region):
        stream = torch.npu.current_stream(self.device).npu_stream
        if hasattr(region, "capture_stream") and region.capture_stream.npu_stream == region.execution.npu_stream:
            raise RuntimeError("GDN recording stream must differ from the execution stream")
        if stream == region.execution.npu_stream:
            cmd = self.warmup
        elif hasattr(region, "capture_stream") and stream == region.capture_stream.npu_stream:
            cmd = self.capture
        else:
            raise RuntimeError("Unexpected GDN recording stream")
        rc = self.lib.gdn_tp8_record(cmd, ct.sizeof(cmd), self.pointers, 9, stream)
        if rc:
            raise RuntimeError(f"gdn_tp8_record failed: {rc}")


class Recurrence:
    def __init__(self, driver, n, state):
        if n not in (1, 2) or state.shape != _STATE or state.dtype != torch.float32:
            raise ValueError("Expected one or two TP8 rows with FP32 SSM storage")
        self.driver, self.n = driver, n
        self.steps = []
        source = state.new_empty(_STATE)
        for _ in range(n):
            step = _Step(driver.lib, source)
            self.steps.append(step)
            source = step.column
        self.raw_checks = 0

    def poison(self):
        for step in self.steps:
            for tensor in step.args[:-1]:
                tensor.fill_(float("nan"))

    def record(self, region, state, q, k, v, decay, beta, *, store_prefix):
        tensors = (state, q, k, v, decay, beta)
        shapes = (_STATE, *((self.n, 4, 128),) * 3, (self.n, 4), (self.n, 4))
        if any(
            t.device != region.device or t.dtype != torch.float32 or t.shape != s
            for t, s in zip(tensors, shapes, strict=True)
        ):
            raise ValueError("Unexpected fused GDN input geometry")
        self.steps[0].source.copy_(state)
        for i, step in enumerate(self.steps):
            for dest, operand in zip((step.q, step.k, step.v), (q, k, v), strict=True):
                dest.copy_(operand[i : i + 1])
            for dest, gate in ((step.decay, decay), (step.beta, beta)):
                dest.zero_()
                dest[:4].copy_(gate[i])
            step.submit(region)
            store_prefix(i, step.column)
        return torch.cat([step.raw for step in self.steps])

    def checked_reference(self, controller, initial, operands):
        # This is a worker control, not the small synthetic absolute bound.
        try:
            result, (final, raw, columns) = self.driver.fused._compare_pair(
                controller,
                self.driver.gdn,
                initial,
                *operands,
                record_steps=True,
                atol=2e-3,
                rtol=1e-2,
                commit=True,
            )
        except self.driver.fused._Unsupported as exc:
            raise RuntimeError(f"Unsupported native GDN reference: {exc}") from exc
        if not result["passed"] or len(columns) != self.n or not ordered.segment._bitwise_equal(final, columns[-1]):
            raise RuntimeError(f"Ordinary and native FP32 recurrence disagree: {result}")
        self.expect(initial, operands, raw, columns)
        return result, raw, columns

    def reference(self, state, q, k, v, decay, beta, *, store_prefix):
        initial = state.clone()
        columns = []

        def save(i, column):
            columns.append(column.detach().clone())
            store_prefix(i, column)

        raw = self.driver.eager._fuse(state, q, k, v, decay, beta, save)
        self.expect(initial, (q, k, v, decay, beta), raw, columns)
        self.raw_matches_live = self.raw_matches_live and ordered.segment._bitwise_equal(
            self.live_raw, self.expected[-1]
        )
        return raw

    def expect(self, initial, operands, raw, columns):
        # FP16 gating and page packing can both hide FP32 differences.
        if len(columns) != self.n or len(operands) != 5:
            raise ValueError("Incomplete FP32 GDN reference")
        self.columns = tuple(t.detach().to("cpu", copy=True) for t in columns)
        self.expected = tuple(t.detach().to("cpu", copy=True) for t in (initial, *operands, raw))

    def audit(self):
        if not self.raw_matches_live:
            return "eager raw output"
        return self.audit_recording()

    def audit_recording(self):
        equal = ordered.segment._bitwise_equal
        initial, q, k, v, decay, beta, raw = self.expected
        if not equal(self.steps[0].source, initial):
            return "initial SSM"
        for i, step in enumerate(self.steps):
            if not equal(step.column, self.columns[i]):
                return f"native state at token {i}"
            for tensor, expected in ((step.q, q), (step.k, k), (step.v, v), (step.raw, raw)):
                if not equal(tensor, expected[i : i + 1]) or not torch.isfinite(expected[i]).all():
                    return f"vector or raw output at token {i}"
            for gate, expected in ((step.decay, decay), (step.beta, beta)):
                actual = gate.cpu()
                if (
                    not torch.isfinite(actual).all()
                    or not equal(actual[:4], expected[i])
                    or actual[4:].count_nonzero()
                ):
                    return f"padded gate at token {i}"
        self.raw_checks += self.n
        return None


class _Pair(ordered._Pair):
    def __init__(self, *args, driver):
        super().__init__(*args)
        for i, sample in enumerate(self.samples):
            # A live snapshot may use FP16 storage. Never round intermediate
            # prefixes to the page dtype or pass the snapshot to the raw ABI.
            template = self.inputs[4 + 2 * i]
            sample.ssm = Recurrence(driver, sample.rows, torch.empty_like(template, dtype=torch.float32))

    def stage(self, values):
        super().stage(values)
        for sample in self.samples:
            for step in sample.ssm.steps:
                step.check_storage()

    def _execute(self, block, pending, history, state, sample, *, eager=False):
        expert = sample.eager if eager else partial(sample.routed, self)
        run = sample.ssm.reference if eager else partial(sample.ssm.record, self)
        return self.execute(block, pending, history, state, self.reduce, expert, recurrence=run)

    def poison(self):
        super().poison()
        for sample in self.samples:
            sample.ssm.poison()


class FusedCheck(ordered.OrderedInt8Check):
    def __init__(self, *args, driver, **kwargs):
        super().__init__(*args, **kwargs)
        self.driver = driver
        self.region_type = partial(_Pair, driver=driver)

    def _live(self, region, index, original, kwargs):
        self.driver.live_raw = None
        result = super()._live(region, index, original, kwargs)
        ssm = region.samples[index].ssm
        ssm.live_raw = self.driver.live_raw
        ssm.raw_matches_live = ssm.live_raw is not None
        return result

    def _check_ordered(self, region, replay, expected):
        errors = []

        def audited():
            replay()
            for i, sample in enumerate(region.samples, 4):
                if error := sample.ssm.audit():
                    errors.append(f"block {i}: {error}")

        # Never exit between the two collectives on just one rank.
        super()._check_ordered(region, audited, expected)
        failed = self.agree(errors)
        if failed or errors:
            raise RuntimeError(f"Fused GDN raw replay mismatch: {failed or errors}")

    def stats(self):
        result = super().stats()
        plans = [s.ssm for r, _ in self.graphs.values() for s in r.samples]
        live, eager = self.driver.live.stats(), self.driver.eager.stats()
        result.update(
            gdn_descriptors=sum(len(plan.steps) for plan in plans),
            gdn_live_segments=live["calls"],
            gdn_live_rows=live["fused_launches"],
            gdn_eager_rows=eager["fused_launches"],
            gdn_raw_checks=sum(plan.raw_checks for plan in plans),
            gdn_max_abs_raw=self.driver.max_abs_raw,
            gdn_max_abs_prefix=self.driver.max_abs_prefix,
        )
        return result
