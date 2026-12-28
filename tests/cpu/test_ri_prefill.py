# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the read-only fixed-row shape drift diagnostic."""

import json
from contextlib import ExitStack
from types import SimpleNamespace as NS

import pytest
import torch

from tools import ri_prefill_910a as ri

K = 8
GDN_QKVZ_N = 8
GDN_BA_N = 2
QSA_QKV_N = 10
MAX_ROWS = 16


class _Projection:
    def __init__(self, width, *, tp_size=8, return_bias=True):
        g = torch.Generator().manual_seed(width)
        self.weight = (torch.randn(width, K, generator=g) * 0.25).half()
        self.input_size = K
        self.output_size_per_partition = width
        self.tp_size = tp_size
        self.bias = None
        self.gather_output = False
        self.skip_bias_add = False
        self.return_bias = return_bias
        self.seen = []

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        if x.ndim == 2 and x.shape[1] == K:
            rows = [(x[i].float() @ self.weight.float().T).half() for i in range(len(x))]
            out = torch.stack(rows) if rows else x.new_empty((0, self.weight.shape[0]))
        else:
            out = torch.zeros(*x.shape[:-1], self.weight.shape[0], dtype=x.dtype)
        return (out, None) if self.return_bias else out


class _GDN:
    def __init__(self, prefix, tp=8, return_bias=True, gqa=False, packed=False, pcp=False):
        self.prefix = prefix
        self.gqa_interleaved_layout = gqa
        self.use_packed_gdn = packed
        self.in_proj_qkvz = _Projection(GDN_QKVZ_N, tp_size=tp, return_bias=return_bias)
        self.in_proj_ba = _Projection(GDN_BA_N, tp_size=tp, return_bias=return_bias)
        self.out_proj = NS(pcp_group=object() if pcp else None)


class _QSA:
    def __init__(self, layer_name, tp=8, fused=False, return_bias=True):
        self.layer_name = layer_name
        self.fuse_indexer_projection = fused
        self.qkv_proj = _Projection(QSA_QKV_N, tp_size=tp, return_bias=return_bias)
        self.indexer = NS(raw_key_cache=NS(prefix=f"{layer_name}.indexer.raw_key_cache"))


class _Runner:
    def __init__(self, layers, hc_sp=False):
        # Mirror worker.get_model() -> Qwen4ExpForCausalLM -> .model.layers
        self.model = NS(model=NS(layers=layers, use_hc_sequence_parallel=hc_sp))

    def get_model(self):
        return self.model


def layers_of(runner):
    return runner.get_model().model.layers


def build_runner(*, tp=8, hc_sp=False, gdn_attrs=None, qsa_attrs=None, return_bias=True, layers=40):
    gdn_attrs = gdn_attrs or {}
    qsa_attrs = qsa_attrs or {}
    out = []
    for i in range(layers):
        if i % 4 == 3:
            out.append(
                NS(self_attn=_QSA(f"model.layers.{i}.self_attn.attn", tp=tp, return_bias=return_bias, **qsa_attrs))
            )
        else:
            out.append(
                NS(linear_attn=_GDN(f"model.layers.{i}.linear_attn", tp=tp, return_bias=return_bias, **gdn_attrs))
            )
    return _Runner(out, hc_sp=hc_sp)


def gdn_meta(rows, **over):
    meta = NS(
        num_prefills=1,
        num_prefill_tokens=rows,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=rows,
        prefill_query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        non_spec_query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        prefill_state_indices=torch.tensor([1], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False]),
        has_initial_state=torch.tensor([False]),
        spec_token_indx=None,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        spec_query_start_loc=None,
        non_spec_token_indx=None,
        checkpoint=None,
        flashinfer_checkpoint_plan=None,
        prefill_checkpoint=None,
        aiter_checkpoint_chunk_indices=None,
        pcp_local_idx=None,
        pcp_scatter_idx=None,
        pcp_scatter_mask=None,
    )
    for key, value in over.items():
        setattr(meta, key, value)
    return meta


def qsa_meta(rows, **over):
    main = NS(
        num_actual_tokens=rows,
        max_query_len=rows,
        pcp_full_graph=False,
        qsa_idle_eager=False,
        qsa_qli_decode=False,
        qsa_dcp_batches=None,
    )
    index = NS(
        num_prefills=1,
        num_prefill_tokens=rows,
        num_decodes=0,
        num_decode_tokens=0,
        num_actual_tokens=rows,
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        max_query_len=rows,
        max_seq_len=rows,
        seq_lens=torch.tensor([rows], dtype=torch.int32),
        logical_positions=torch.arange(rows, dtype=torch.int32),
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        spec_token_indx=None,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        spec_query_start_loc=None,
        non_spec_token_indx=None,
        checkpoint=None,
        flashinfer_checkpoint_plan=None,
        prefill_checkpoint=None,
        aiter_checkpoint_chunk_indices=None,
        pcp_local_idx=None,
        pcp_scatter_idx=None,
        pcp_scatter_mask=None,
    )
    for key, value in over.items():
        if hasattr(main, key):
            setattr(main, key, value)
        else:
            setattr(index, key, value)
    return main, index


def make_ctx(gdn_meta_=None, qsa_meta_=None, **over):
    metadata = {}
    if gdn_meta_ is not None:
        metadata["model.layers.0.linear_attn"] = gdn_meta_
    if qsa_meta_ is not None:
        main, index = qsa_meta_
        metadata["model.layers.3.self_attn.attn"] = main
        metadata["model.layers.3.self_attn.attn.indexer.raw_key_cache"] = index
    ctx = NS(attn_metadata=metadata, cudagraph_runtime_mode=None, is_padding=None)
    for key, value in over.items():
        setattr(ctx, key, value)
    return ctx


@pytest.fixture
def patch_ctx(monkeypatch):
    def install(ctx):
        monkeypatch.setattr(ri, "_ctx", lambda: ctx)

    return install


def _gdn_proj(runner):
    return layers_of(runner)[0].linear_attn.in_proj_qkvz


def _qsa_proj(runner):
    return layers_of(runner)[3].self_attn.qkv_proj


def x_rows(rows, k=K):
    return torch.randn(rows, k, dtype=torch.float16, generator=torch.Generator().manual_seed(rows * 100 + k))


@pytest.mark.parametrize("rows", [2, 3, 5, 8, 15, 16])
def test_four_samples_per_shape_return_original_and_record_drift(patch_ctx, rows):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(rows), qsa_meta(rows)))
    x = x_rows(rows)
    # The first original result is the model-visible output; it must match an
    # unwrapped projection on the same frozen input exactly.
    reference = build_runner()
    expected_gdn, _ = _gdn_proj(reference)(x)
    expected_qsa, _ = _qsa_proj(reference)(x)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        gdn = _gdn_proj(runner)
        qsa = _qsa_proj(runner)
        out_gdn, bias = gdn(x)
        out_qsa, _ = qsa(x)
        assert bias is None
        assert torch.equal(out_gdn, expected_gdn) and out_gdn.shape == (rows, GDN_QKVZ_N)
        assert torch.equal(out_qsa, expected_qsa) and out_qsa.shape == (rows, QSA_QKV_N)
        pairs = [(rows, K)] * 4 + [(MAX_ROWS, K)] * 4
        assert gdn.seen == pairs and qsa.seen == pairs
        stats = control.stats()
        assert stats["calls"] == 2 and stats["verify_calls"] == 2
        assert stats["sites"] == 2 and stats["registered"] == 70
        assert stats["rows"] == 2 * rows and stats["padded_rows"] == 2 * MAX_ROWS
        assert stats["fallbacks"] == 0 and stats["max_rows"] == MAX_ROWS
        assert stats["kinds"] == {"gdn_qkvz": 1, "qsa_qkv": 1}
        assert stats["shapes"] == {str(rows): 2}
        assert stats["drift"] == {
            "gdn_qkvz": {"samples": 1, "original": 0, "padded": 0, "cross": 0, "max_abs": 0.0},
            "qsa_qkv": {"samples": 1, "original": 0, "padded": 0, "cross": 0, "max_abs": 0.0},
        }
        json.dumps(stats, allow_nan=False)


def test_stats_is_json_serializable_and_has_required_keys(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5), qsa_meta(5)))
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        _gdn_proj(runner)(x_rows(5))
        stats = control.stats()
        assert set(stats) == {
            "calls",
            "verify_calls",
            "sites",
            "registered",
            "kinds",
            "rows",
            "padded_rows",
            "fallbacks",
            "max_rows",
            "shapes",
            "drift",
        }
        assert stats["verify_calls"] == stats["calls"] == 1
        assert stats["sites"] == 1 and stats["registered"] == 70
        assert stats["kinds"] == {"gdn_qkvz": 1}
        assert json.loads(json.dumps(stats, allow_nan=False)) == stats


def test_waveform_drift_counts_and_max_abs(patch_ctx):
    class _Flaky(_Projection):
        def __init__(self, width):
            super().__init__(width)
            self.n = 0

        def forward(self, x):
            out, bias = super().forward(x)
            self.n += 1
            if len(x) == 5:
                if self.n == 2:  # second natural sample changes
                    out = out + 0.25
            else:
                if self.n == 5:  # first padded sample changes
                    out = out + 0.5
            return out, bias

    runner = build_runner()
    layers_of(runner)[0].linear_attn.in_proj_qkvz = _Flaky(GDN_QKVZ_N)
    patch_ctx(make_ctx(gdn_meta(5)))
    proj = _gdn_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        original, _ = proj(x_rows(5))
        assert original.shape == (5, GDN_QKVZ_N)
        drift = control.stats()["drift"]["gdn_qkvz"]
        assert drift == {"samples": 1, "original": 1, "padded": 1, "cross": 1, "max_abs": drift["max_abs"]}
        assert drift["max_abs"] >= 0.5


def test_drift_only_compares_the_valid_rows(patch_ctx):
    class _Tail(_Projection):
        def forward(self, x):
            out, bias = super().forward(x)
            if len(x) == MAX_ROWS:
                out[5:].fill_(len(self.seen))
            return out, bias

    runner = build_runner()
    layers_of(runner)[0].linear_attn.in_proj_qkvz = _Tail(GDN_QKVZ_N)
    patch_ctx(make_ctx(gdn_meta(5)))
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        _gdn_proj(runner)(x_rows(5))
        assert control.stats()["drift"]["gdn_qkvz"]["padded"] == 0


def test_original_shape_and_exact_bytes_are_never_substituted(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5)))
    proj = _gdn_proj(runner)
    x = x_rows(5)
    expected, _ = _Projection(GDN_QKVZ_N)(x)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        out, bias = proj(x)
        assert bias is None and out.shape == (5, GDN_QKVZ_N)
        # The returned tensor is the first original call's object, not a recomputation.
        assert torch.equal(out, expected)
        assert control.stats()["drift"]["gdn_qkvz"]["cross"] == 0


def test_return_bias_false_and_tp4_supported(patch_ctx):
    for tp in (4, 8):
        runner = build_runner(tp=tp, return_bias=False)
        patch_ctx(make_ctx(gdn_meta(3), qsa_meta(3)))
        with ExitStack() as stack:
            control = ri.attach(stack, runner)
            gdn_out = _gdn_proj(runner)(x_rows(3))
            qsa_out = _qsa_proj(runner)(x_rows(3))
            assert isinstance(gdn_out, torch.Tensor) and gdn_out.shape == (3, GDN_QKVZ_N)
            assert isinstance(qsa_out, torch.Tensor) and qsa_out.shape == (3, QSA_QKV_N)
            assert control.stats()["calls"] == 2


def test_boundary_row_counts_fall_back_after_one_original_call(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(1), qsa_meta(1)))
    proj = _gdn_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        proj(x_rows(1))
        proj(x_rows(MAX_ROWS + 1))
        stats = control.stats()
        assert stats["calls"] == 0 and stats["verify_calls"] == 0
        assert stats["fallbacks"] == 2
        assert proj.seen == [(1, K), (MAX_ROWS + 1, K)]


def test_exactly_max_rows_still_runs_both_groups(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(MAX_ROWS)))
    proj = _gdn_proj(runner)
    x = x_rows(MAX_ROWS)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        proj(x)
        assert proj.seen == [(MAX_ROWS, K)] * 8
        stats = control.stats()
        assert stats["calls"] == 1 and stats["rows"] == MAX_ROWS and stats["padded_rows"] == MAX_ROWS
        assert stats["drift"]["gdn_qkvz"]["cross"] == 0


def test_repeats_accumulate_samples(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5)))
    proj = _gdn_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        proj(x_rows(5))
        proj(x_rows(5))
        stats = control.stats()
        assert stats["drift"]["gdn_qkvz"]["samples"] == 2
        assert stats["drift"]["gdn_qkvz"]["original"] == 0
        assert stats["drift"]["gdn_qkvz"]["padded"] == 0
        assert stats["drift"]["gdn_qkvz"]["cross"] == 0
        assert stats["shapes"] == {"5": 2}


def test_non_finite_or_bad_shape_in_any_diagnostic_call_raises(patch_ctx):
    class _NaN(_Projection):
        def forward(self, x):
            out, bias = super().forward(x)
            if len(x) == MAX_ROWS:
                return out + float("nan"), bias
            return out, bias

    runner = build_runner()
    layers_of(runner)[0].linear_attn.in_proj_qkvz = _NaN(GDN_QKVZ_N)
    proj = _gdn_proj(runner)
    patch_ctx(make_ctx(gdn_meta(5)))
    with pytest.raises(AssertionError, match="Non-finite"):
        with ExitStack() as stack:
            ri.attach(stack, runner)
            proj(x_rows(5))
    assert "forward" not in vars(proj)


def test_bad_shape_in_any_diagnostic_call_raises(patch_ctx):
    class _Short(_Projection):
        def forward(self, x):
            out, bias = super().forward(x)
            if len(x) == MAX_ROWS:
                return out[:-1], bias
            return out, bias

    runner = build_runner()
    layers_of(runner)[0].linear_attn.in_proj_qkvz = _Short(GDN_QKVZ_N)
    proj = _gdn_proj(runner)
    patch_ctx(make_ctx(gdn_meta(5)))
    with pytest.raises(AssertionError, match="unexpected row count"):
        with ExitStack() as stack:
            ri.attach(stack, runner)
            proj(x_rows(5))
    assert "forward" not in vars(proj)


def test_unexpected_original_result_type_raises(patch_ctx):
    class _Weird(_Projection):
        def forward(self, x):
            return 7

    runner = build_runner()
    layers_of(runner)[0].linear_attn.in_proj_qkvz = _Weird(GDN_QKVZ_N)
    proj = _gdn_proj(runner)
    patch_ctx(make_ctx(gdn_meta(5)))
    with pytest.raises(AssertionError, match="Unexpected projection result"):
        with ExitStack() as stack:
            ri.attach(stack, runner)
            proj(x_rows(5))


@pytest.mark.parametrize(
    "change",
    [
        {"num_decodes": 1, "num_decode_tokens": 5},
        {"num_spec_decodes": 1},
        {"spec_sequence_masks": torch.tensor([True])},
        {"spec_state_indices_tensor": torch.tensor([[1, 2]])},
        {"checkpoint": NS()},
        {"aiter_checkpoint_chunk_indices": torch.tensor([0])},
        {"pcp_local_idx": torch.tensor([0])},
        {"num_prefills": 2},
        {"num_prefill_tokens": 4},
        {"num_actual_tokens": 4},
        {"prefill_query_start_loc": torch.tensor([0, 4])},
        {"prefill_state_indices": torch.tensor([1, 2])},
        {"prefill_has_initial_state": torch.tensor([True])},
        {"has_initial_state": torch.tensor([True])},
        {"non_spec_query_start_loc": torch.tensor([0, 4])},
    ],
)
def test_gdn_metadata_gates_fall_back(patch_ctx, change):
    rows = 5
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(rows, **change)))
    proj = _gdn_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        proj(x_rows(rows))
        stats = control.stats()
        assert stats["calls"] == 0 and stats["verify_calls"] == 0
        assert stats["fallbacks"] == 1 and stats["drift"] == {}
        assert proj.seen == [(rows, K)]


@pytest.mark.parametrize(
    "change",
    [
        {"num_decodes": 1, "num_decode_tokens": 5},
        {"num_spec_decodes": 1},
        {"spec_sequence_masks": torch.tensor([True])},
        {"checkpoint": NS()},
        {"num_prefills": 2},
        {"num_prefill_tokens": 4},
        {"query_start_loc": torch.tensor([0, 4])},
        {"max_query_len": 4},
        {"max_seq_len": 4},
        {"seq_lens": torch.tensor([9], dtype=torch.int32)},
        {"logical_positions": torch.arange(1, 6, dtype=torch.int32)},
        {"token_to_req": torch.ones(5, dtype=torch.int32)},
    ],
)
def test_qsa_metadata_gates_fall_back(patch_ctx, change):
    rows = 5
    runner = build_runner()
    patch_ctx(make_ctx(qsa_meta_=qsa_meta(rows, **change)))
    proj = _qsa_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        proj(x_rows(rows))
        stats = control.stats()
        assert stats["calls"] == 0 and stats["verify_calls"] == 0
        assert stats["fallbacks"] == 1 and stats["drift"] == {}
        assert proj.seen == [(rows, K)]


def test_v2_uses_model_capacity_and_exact_live_sequence_lengths(patch_ctx):
    runner = build_runner()
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        for length in (5, 7):
            main, index = qsa_meta(5, max_seq_len=4096, seq_lens=torch.tensor([length]))
            patch_ctx(make_ctx(qsa_meta_=(main, index)))
            _qsa_proj(runner)(x_rows(5))
        assert control.stats()["calls"] == 1
        assert control.stats()["fallbacks"] == 1


def test_ctx_gates_and_missing_metadata_fall_back(patch_ctx):
    runner = build_runner()
    proj = _gdn_proj(runner)
    x = x_rows(5)
    contexts = [
        make_ctx(),
        make_ctx(gdn_meta(5), cudagraph_runtime_mode=NS(name="FULL")),
        make_ctx(gdn_meta(5), is_padding=torch.tensor([False] * 4 + [True])),
        make_ctx(gdn_meta(5), is_padding=torch.zeros(5, dtype=torch.int32)),
        make_ctx(gdn_meta(5), is_padding=torch.zeros(6, dtype=torch.bool)),
        NS(
            attn_metadata=[{"model.layers.0.linear_attn": gdn_meta(5)}],
            cudagraph_runtime_mode=None,
            is_padding=None,
        ),
        None,
    ]
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        for ctx in contexts:
            patch_ctx(ctx)
            proj(x)
        stats = control.stats()
        assert stats["calls"] == 0 and stats["fallbacks"] == len(contexts)
        assert proj.seen == [(5, K)] * len(contexts)


def test_v2_zero_padding_mask_and_qsa_layer_name_are_accepted(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5), qsa_meta(5), is_padding=torch.zeros(5, dtype=torch.bool)))
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        for proj in (_gdn_proj(runner), _qsa_proj(runner)):
            proj(x_rows(5))
            assert proj.seen == [(5, K)] * 4 + [(MAX_ROWS, K)] * 4
        stats = control.stats()
        assert stats["sites"] == 2 and stats["calls"] == 2
        assert stats["kinds"] == {"gdn_qkvz": 1, "qsa_qkv": 1}


def test_unexpected_input_shapes_and_types_fall_back(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5), qsa_meta(5)))
    gdn = _gdn_proj(runner)
    qsa = _qsa_proj(runner)
    inputs = [
        torch.randn(5, K, dtype=torch.bfloat16),
        torch.randn(5, K + 1, dtype=torch.float16),
        torch.randn(5, K, dtype=torch.float16, requires_grad=True),
        torch.randn(2, 5, K, dtype=torch.float16),
        torch.randn(5, K + 4, dtype=torch.float16),
    ]
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        for value in inputs:
            gdn(value)
        qsa(torch.randn(5, K + 1, dtype=torch.float16))
        stats = control.stats()
        assert stats["calls"] == 0 and stats["verify_calls"] == 0
        assert stats["fallbacks"] == len(inputs) + 1


def test_fake_tensors_fall_back(patch_ctx):
    from torch._subclasses.fake_tensor import FakeTensorMode

    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5)))
    proj = _gdn_proj(runner)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = torch.empty(5, K, dtype=torch.float16)
            assert type(fake).__name__ == "FakeTensor"
            out = proj(fake)
            assert "FakeTensor" in type(out[0]).__name__
        stats = control.stats()
        assert stats["calls"] == 0 and stats["fallbacks"] == 1


def test_attention_and_class_forward_are_not_wrapped_or_patched(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5), qsa_meta(5)))
    original_cls = _Projection.forward
    layer0 = layers_of(runner)[0]
    layer3 = layers_of(runner)[3]
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        assert "forward" not in vars(layer0.linear_attn)
        assert "forward" not in vars(layer3.self_attn)
        assert "forward" in vars(layer0.linear_attn.in_proj_qkvz)
        assert "forward" in vars(layer3.self_attn.qkv_proj)
        assert _Projection.forward is original_cls
        x = x_rows(5)
        layer0.linear_attn.in_proj_qkvz(x)
        layer3.self_attn.qkv_proj(x)
        stats = control.stats()
        assert stats["calls"] == 2 and stats["verify_calls"] == 2
    assert "forward" not in vars(layer0.linear_attn.in_proj_qkvz)
    assert "forward" not in vars(layer3.self_attn.qkv_proj)
    assert control.closed
    assert layer0.linear_attn.in_proj_qkvz(x)[0].shape == (5, GDN_QKVZ_N)


def test_metadata_cache_and_input_are_not_mutated(patch_ctx):
    runner = build_runner()
    gmeta = gdn_meta(5)
    main, index = qsa_meta(5)
    gsnapshot = dict(vars(gmeta))
    msnapshot = dict(vars(main))
    isnapshot = dict(vars(index))
    ctx = make_ctx(gmeta, (main, index))
    patch_ctx(ctx)
    x = x_rows(5)
    x_copy = x.clone()
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        gdn = _gdn_proj(runner)
        qsa = _qsa_proj(runner)
        gdn(x)
        qsa(x)
        assert set(vars(gmeta)) == set(gsnapshot)
        assert set(vars(main)) == set(msnapshot)
        assert set(vars(index)) == set(isnapshot)
        for key in gsnapshot:
            assert vars(gmeta)[key] is gsnapshot[key]
        assert ctx.attn_metadata["model.layers.0.linear_attn"] is gmeta
        assert ctx.attn_metadata["model.layers.3.self_attn.attn"] is main
        assert torch.equal(x, x_copy)
        assert control.stats()["calls"] == 2


def test_undo_restores_and_double_attach_is_refused(patch_ctx):
    runner = build_runner()
    patch_ctx(make_ctx(gdn_meta(5)))
    proj = _gdn_proj(runner)
    x = x_rows(5)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        with pytest.raises(ValueError, match="already has an instance forward"):
            ri.attach(stack, runner)
        proj(x)
        assert control.stats()["calls"] == 1
    assert "forward" not in vars(proj)
    assert control.closed
    proj.seen.clear()
    out, _ = proj(x)
    assert proj.seen == [(5, K)] and out.shape == (5, GDN_QKVZ_N)


def test_existing_instance_override_is_refused_and_rollback_leaves_nothing():
    runner = build_runner()
    target = layers_of(runner)[4].linear_attn.in_proj_qkvz
    sentinel = lambda x: ("sentinel", x)  # noqa: E731
    target.forward = sentinel
    with pytest.raises(ValueError, match="already has an instance forward"):
        with ExitStack() as stack:
            ri.attach(stack, runner)
    assert target.forward is sentinel
    assert "forward" not in vars(layers_of(runner)[0].linear_attn.in_proj_qkvz)
    del target.forward


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"tp": 2}, "not TP4/TP8"),
        ({"tp": 1}, "not TP4/TP8"),
        ({"hc_sp": True}, "HC sequence parallelism"),
        ({"layers": 39}, "40 layers"),
        ({"gdn_attrs": {"gqa": True}}, "non-interleaved"),
        ({"gdn_attrs": {"packed": True}}, "Packed/interleaved"),
        ({"gdn_attrs": {"pcp": True}}, "PCP GDN"),
        ({"qsa_attrs": {"fused": True}}, "Fused QSA"),
    ],
)
def test_attach_rejects_unsupported_configuration(kwargs, message):
    runner = build_runner(**kwargs)
    with pytest.raises(ValueError, match=message):
        with ExitStack() as stack:
            ri.attach(stack, runner)


def test_attach_rejects_bias_gather_and_skip_bias_add():
    for attr, value, message in (
        ("bias", torch.zeros(GDN_QKVZ_N), "has a bias"),
        ("gather_output", True, "gathers outputs"),
        ("skip_bias_add", True, "skips bias add"),
    ):
        runner = build_runner()
        proj = _gdn_proj(runner)
        setattr(proj, attr, value)
        with pytest.raises(ValueError, match=message):
            with ExitStack() as stack:
                ri.attach(stack, runner)


def test_attach_requires_runner_get_model_and_both_layer_kinds():
    with pytest.raises(ValueError, match="get_model"):
        with ExitStack() as stack:
            ri.attach(stack, NS(model=NS(layers=[])))
    layers = [NS(linear_attn=_GDN(f"model.layers.{i}.linear_attn")) for i in range(40)]
    with pytest.raises(ValueError, match="both GDN and QSA"):
        with ExitStack() as stack:
            ri.attach(stack, _Runner(layers))


def test_multi_prompt_lengths_accumulate_stats(patch_ctx):
    runner = build_runner()
    proj = _gdn_proj(runner)
    ctx = make_ctx(gdn_meta(2))
    patch_ctx(ctx)
    with ExitStack() as stack:
        control = ri.attach(stack, runner)
        for rows in (2, 5, 16, 7):
            ctx.attn_metadata["model.layers.0.linear_attn"] = gdn_meta(rows)
            out, _ = proj(x_rows(rows))
            assert out.shape == (rows, GDN_QKVZ_N)
        stats = control.stats()
        assert stats["calls"] == 4 and stats["verify_calls"] == 4
        assert stats["rows"] == 30 and stats["padded_rows"] == 4 * MAX_ROWS
        assert stats["fallbacks"] == 0 and stats["sites"] == 1
        assert stats["kinds"] == {"gdn_qkvz": 1}
        assert stats["shapes"] == {"2": 1, "5": 1, "7": 1, "16": 1}
        entry = stats["drift"]["gdn_qkvz"]
        assert entry["samples"] == 4 and entry["original"] == 0 and entry["padded"] == 0 and entry["cross"] == 0
