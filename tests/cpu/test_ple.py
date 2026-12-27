"""CPU contract tests for the 910A eager PLE dilated short-conv fallback."""

import itertools

import pytest
import torch
from helpers import load_overlay

M = load_overlay("models/qwen4_exp/ple_910a.py")
C, K, DIL = 16, 4, 2
L, W, SLOTS, NULL = (K - 1) * DIL, 8, 6, M.NULL_BLOCK_ID


def _slots(n):
    return [s for s in range(SLOTS) if s != NULL][:n]


def _poison(state, *rows):
    for row in rows:
        state[row] = float("nan")
    if 0 <= NULL < SLOTS:
        state[NULL] = float("nan")


def _same(a, b):
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))


def _ref(x, res_in, state, weights, sids, qsl, init, outer=None):
    """Independent per-position reference; native state is [slots, W, C]."""
    state = state.clone()
    conv = torch.zeros_like(res_in)
    for r, sid in enumerate(sids):
        q0, q1 = qsl[r], qsl[r + 1]
        if sid == NULL or q1 <= q0:
            continue
        hist = state[sid, :L] if init[r] else torch.zeros(L, C, dtype=state.dtype)
        xr = x[q0:q1]
        comb_f = torch.cat((hist.float(), xr.float()), 0)
        for j in range(q1 - q0):
            acc = sum(weights[:, k].float() * comb_f[j + k * DIL].float() for k in range(K))
            c32 = acc.to(res_in.dtype).float()
            conv[q0 + j] = (c32 * torch.sigmoid(c32)).to(res_in.dtype)
        state[sid, :L] = torch.cat((hist, xr.to(state.dtype)), 0)[q1 - q0 : q1 - q0 + L]
    if outer is None:
        return conv, state
    fused = (res_in + conv).to(res_in.dtype)
    return (outer.float() + fused.float()).to(res_in.dtype), state


def _ref_spec(x, res_in, state, weights, sids, qsl, num_acc, outer=None, spec_query_len=2):
    """Independent k=1 reference: roll back by num_acc, then append the query."""
    state = state.clone()
    width = state.shape[1]
    conv = torch.zeros_like(res_in)
    for r, sid in enumerate(sids):
        q0, q1 = qsl[r], qsl[r + 1]
        qlen = q1 - q0
        off = min(max(int(num_acc[r]) - 1, 0), spec_query_len - 1)
        hist = state[sid, off : off + L] if sid != NULL and L > 0 else torch.zeros(L, C, dtype=state.dtype)
        xr = x[q0:q1]
        if qlen > 0:
            comb_f = torch.cat((hist.float(), xr.float()), 0) if L > 0 else xr.float()
            for j in range(qlen):
                acc = sum(weights[:, k].float() * comb_f[j + k * DIL].float() for k in range(K))
                c32 = acc.to(res_in.dtype).float()
                conv[q0 + j] = (c32 * torch.sigmoid(c32)).to(res_in.dtype)
        if sid != NULL:
            comb_s = torch.cat((hist, xr.to(state.dtype)), 0)
            write_n = min(L + qlen - 1, width)
            if write_n > 0:
                state[sid, :write_n] = comb_s[1 : 1 + write_n].clone()
    if outer is None:
        return conv, state
    fused = (res_in + conv).to(res_in.dtype)
    return (outer.float() + fused.float()).to(res_in.dtype), state


def test_segmented_prefill_multirequest_dirty_and_sd():
    torch.manual_seed(0)
    weights = torch.randn(C, K) * 0.3
    toks = torch.randn(30, C) * 0.7
    chunks = [toks[0:10], toks[10:23], toks[23:26], toks[26:30]]
    slots = _slots(4)
    sids = [slots[0], slots[1], NULL, slots[2]]
    state = torch.randn(SLOTS, W, C) * 0.4
    state[:, L:] = 99.0
    _poison(state, *slots)
    before = state.clone()
    q_all = [0, 10, 23, 26, 30]
    ref_out, ref_state = _ref(toks, torch.zeros_like(toks), before.clone(), weights, sids, q_all, [False] * 4)
    ranges = [[(0, 4), (0, 6), (0, 1), (0, 2)], [(4, 10), (6, 13), (1, 3), (2, 4)]]
    pieces = [[] for _ in sids]
    got_state = before.clone()
    for ci, rg in enumerate(ranges):
        c_in = torch.cat([chunks[i][a:b] for i, (a, b) in enumerate(rg)])
        qsl = [0]
        for a, b in rg:
            qsl.append(qsl[-1] + b - a)
        c_out = torch.empty_like(c_in)
        M.ple_conv(
            c_in,
            c_out,
            got_state,
            weights,
            torch.tensor(sids),
            None,
            mode="prefill",
            dilation=DIL,
            query_start_loc=torch.tensor(qsl),
            has_initial_states=torch.tensor([ci > 0] * 4),
        )
        off = 0
        for i, (a, b) in enumerate(rg):
            pieces[i].append(c_out[off : off + b - a])
            off += b - a
    for i in range(4):
        assert torch.allclose(torch.cat(pieces[i]), ref_out[q_all[i] : q_all[i + 1]], atol=1e-6, rtol=1e-5)
    assert _same(got_state[:, L:], before[:, L:]) and _same(got_state, ref_state)
    assert torch.isnan(got_state[slots[3]]).all() and (0 > NULL or torch.isnan(got_state[NULL]).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_decode_token_map_outer_flags_and_dtype(dtype):
    torch.manual_seed(1)
    weights = (torch.randn(C, K) * 0.3).to(dtype)
    slots = _slots(4)
    state = (torch.randn(SLOTS, W, C) * 0.4).to(dtype)
    state[:, L:] = torch.tensor(-33.0, dtype=dtype)
    _poison(state, slots[2], slots[3])
    before = state.clone()
    x, res, outer = ((torch.randn(6, C) * s).to(dtype) for s in (1.0, 5.0, 1.5))
    res_before = res.clone()
    token_map, sids, init = [4, 1, 5, 2], [slots[0], slots[1], NULL, slots[2]], [True, True, True, False]
    M.ple_conv(
        x,
        res,
        state,
        weights,
        torch.tensor(sids),
        outer,
        mode="decode",
        dilation=DIL,
        has_initial_states=torch.tensor(init),
        token_indices=torch.tensor(token_map),
    )
    logical = torch.tensor(token_map)
    ref_out, ref_state = _ref(
        x[logical], res_before[logical], before, weights, sids, [0, 1, 2, 3, 4], init, outer[logical]
    )
    expected = res_before.clone()
    expected[logical] = ref_out
    assert (
        torch.equal(res, expected)
        if dtype == torch.float16
        else torch.allclose(res, expected, atol=1e-6, rtol=1e-5)
    )
    assert torch.equal(res[3], res_before[3]) and _same(state[:, L:], before[:, L:]) and _same(state, ref_state)
    x2, res2 = torch.randn(3, C).to(dtype), torch.zeros(3, C, dtype=dtype)
    sids2 = [slots[0], NULL, slots[1]]
    state2_sd = before.transpose(-1, -2).contiguous().transpose(-1, -2)  # non-contiguous SD
    M.ple_conv(x2, res2, state2_sd, weights, torch.tensor(sids2), None, mode="decode", dilation=DIL)
    ref2, ref_state2 = _ref(x2, torch.zeros_like(x2), before, weights, sids2, [0, 1, 2, 3], [True] * 3)
    assert torch.allclose(res2, ref2, atol=1e-6, rtol=1e-5) and torch.equal(res2[1], torch.zeros(C, dtype=dtype))
    assert _same(state2_sd, ref_state2)


def test_null_and_uninitialized_slots_never_read_poisoned_state():
    torch.manual_seed(2)
    weights = torch.randn(C, K) * 0.3
    slots = _slots(2)
    state = torch.full((SLOTS, W, C), float("nan"))
    x, res = torch.randn(4, C), torch.randn(4, C)
    M.ple_conv(
        x,
        res,
        state,
        weights,
        torch.tensor([NULL]),
        None,
        mode="prefill",
        dilation=DIL,
        query_start_loc=torch.tensor([0, 4]),
        has_initial_states=torch.tensor([True]),
    )
    ref_out, _ = _ref(x, torch.zeros_like(res), torch.zeros_like(state), weights, [NULL], [0, 4], [True])
    assert torch.allclose(res, ref_out, atol=1e-6, rtol=1e-5) and torch.isnan(state).all()
    state = torch.full((SLOTS, W, C), float("nan"))
    x2, res2 = torch.randn(2, C), torch.randn(2, C)
    M.ple_conv(
        x2,
        res2,
        state,
        weights,
        torch.tensor([slots[0]]),
        None,
        mode="prefill",
        dilation=DIL,
        query_start_loc=torch.tensor([0, 2]),
        has_initial_states=torch.tensor([False]),
    )
    assert torch.isfinite(res2).all() and torch.equal(state[slots[0], : L - 2], torch.zeros(L - 2, C))
    assert torch.equal(state[slots[0], L - 2 : L], x2) and torch.isnan(state[slots[0], L:]).all()
    assert all(torch.isnan(state[r]).all() for r in range(SLOTS) if r != slots[0])
    state = torch.full((SLOTS, W, C), float("nan"))
    d_in, d_res = torch.randn(2, C), torch.randn(2, C)
    M.ple_conv(
        d_in,
        d_res,
        state,
        weights,
        torch.tensor([NULL, slots[1]]),
        None,
        mode="decode",
        dilation=DIL,
        has_initial_states=torch.tensor([True, False]),
    )
    assert torch.isfinite(d_res).all() and torch.equal(d_res[0], torch.zeros(C))
    assert torch.equal(state[slots[1], : L - 1], torch.zeros(L - 1, C)) and torch.equal(
        state[slots[1], L - 1], d_in[1]
    )
    assert torch.isnan(state[slots[1], L:]).all() and (0 > NULL or torch.isnan(state[NULL]).all())


def test_spec_k1_two_step_accept_reject_window_and_residual():
    torch.manual_seed(10)
    weights = torch.randn(C, K) * 0.3
    slots = _slots(4)
    state = torch.randn(SLOTS, W, C) * 0.5
    state[:, L + 1 :] = 77.0  # k=1 writes at most L+1 window entries
    _poison(state, slots[3])
    before = state.clone()
    sids = [slots[0], slots[1], NULL, slots[2]]
    qsl = [0, 2, 4, 6, 7]  # full, full, null, short (qlen=1)
    x1 = torch.randn(7, C) * 0.8
    r1, o1 = torch.randn(7, C) * 2.0, torch.randn(7, C) * 1.5
    acc1 = [1, 1, 1, 1]
    res1 = r1.clone()
    M.ple_conv(
        x1,
        res1,
        state,
        weights,
        torch.tensor(sids),
        o1,
        mode="spec",
        dilation=DIL,
        query_start_loc=torch.tensor(qsl),
        num_accepted_tokens=torch.tensor(acc1),
        spec_query_len=2,
    )
    ref1, ref_state1 = _ref_spec(x1, r1, before, weights, sids, qsl, acc1, o1, 2)
    assert torch.allclose(res1, ref1, atol=1e-6, rtol=1e-5) and _same(state, ref_state1)
    # k=1 window: full request writes L+1 entries, short request writes L only.
    assert _same(state[:, L + 1 :], before[:, L + 1 :])
    assert torch.equal(state[slots[0], : L + 1], torch.cat((before[slots[0], 1:L], x1[0:2]), 0))
    assert torch.equal(state[slots[2], :L], torch.cat((before[slots[2], 1:L], x1[6:7]), 0))
    assert _same(state[slots[2], L:], before[slots[2], L:])
    assert (0 > NULL or torch.isnan(state[NULL]).all()) and torch.isnan(state[slots[3]]).all()

    # Two consecutive steps after the rollout: accept->reject then reject->accept.
    for step, acc2 in enumerate(([2, 1, 2, 2], [1, 2, 1, 1])):
        step_before = state.clone()
        x2 = torch.randn(7, C) * 0.8
        r2, o2 = torch.randn(7, C) * 2.0, torch.randn(7, C) * 1.5
        res2 = r2.clone()
        M.ple_conv(
            x2,
            res2,
            state,
            weights,
            torch.tensor(sids),
            o2,
            mode="spec",
            dilation=DIL,
            query_start_loc=torch.tensor(qsl),
            num_accepted_tokens=torch.tensor(acc2),
            spec_query_len=2,
        )
        ref2, ref_state2 = _ref_spec(x2, r2, step_before, weights, sids, qsl, acc2, o2, 2)
        assert torch.allclose(res2, ref2, atol=1e-6, rtol=1e-5), f"step {step}"
        assert _same(state, ref_state2), f"step {step}"
        assert _same(state[:, L + 1 :], step_before[:, L + 1 :])
        # Effective history: accept (acc=2, off=1) keeps both prior tokens;
        # reject (acc=1, off=0) drops the prior rollout's second token.
        for r, (q0, q1) in enumerate(itertools.pairwise(qsl)):
            if sids[r] == NULL:
                continue
            off = min(max(int(acc2[r]) - 1, 0), 1)
            new = torch.cat((step_before[sids[r], off + 1 : off + L], x2[q0:q1]), 0)
            assert torch.equal(state[sids[r], : len(new)], new), f"step {step} req {r}"
            assert _same(state[sids[r], len(new) :], step_before[sids[r], len(new) :])


def test_spec_k1_token_reorder_short_and_trailing_padding():
    torch.manual_seed(11)
    weights = torch.randn(C, K) * 0.3
    slots = _slots(2)
    state = (torch.randn(SLOTS, C, W) * 0.4).transpose(-1, -2)  # non-contiguous SD
    state[:, L + 1 :] = 55.0
    before = state.clone()
    physical = 10
    px, pres, pouter = (torch.randn(physical, C) * s for s in (1.0, 3.0, 2.0))
    pres_before = pres.clone()
    token_map = [7, 1, 4, 0, 9, 2, 5, 3, 6]  # row 8 unused; 3..8 are padding
    logical = torch.tensor(token_map)
    qsl, sids, num_acc = [0, 2, 3], [slots[0], slots[1]], [2, 1]
    M.ple_conv(
        px,
        pres,
        state,
        weights,
        torch.tensor(sids),
        pouter,
        mode="spec",
        dilation=DIL,
        query_start_loc=torch.tensor(qsl),
        num_accepted_tokens=torch.tensor(num_acc),
        spec_query_len=2,
        token_indices=logical,
    )
    ref_out, ref_state = _ref_spec(
        px[logical], pres_before[logical], before, weights, sids, qsl, num_acc, pouter[logical], 2
    )
    expected = pres_before.clone()
    expected[logical] = ref_out
    assert torch.allclose(pres, expected, atol=1e-6, rtol=1e-5)
    assert torch.equal(pres[8], pres_before[8])  # unmapped physical row
    assert _same(state, ref_state)
    assert _same(state[:, L + 1 :], before[:, L + 1 :])
    assert _same(state[slots[1], L:], before[slots[1], L:])  # short request tail


def test_unsupported_and_invalid_arguments():
    torch.manual_seed(3)
    c, k = 8, 3
    weights, state, x, res = torch.randn(c, k), torch.zeros(3, 4, c), torch.randn(2, c), torch.randn(2, c)

    def call(**kw):
        args = {
            "inputs": x,
            "residual": res.clone(),
            "conv_state": state,
            "conv_weights": weights,
            "state_indices": torch.tensor([1]),
            "outer_residual": None,
            "mode": "prefill",
            "dilation": 1,
            "query_start_loc": torch.tensor([0, 2]),
            "has_initial_states": torch.tensor([False]),
        }
        args.update(kw)
        return M.ple_conv(args.pop("inputs"), args.pop("residual"), **args)

    for exc, kw in [
        (ValueError, {"mode": "spec"}),
        (
            ValueError,
            {"mode": "spec", "num_accepted_tokens": torch.tensor([1]), "spec_query_len": 0},
        ),
        (
            ValueError,
            {
                "mode": "spec",
                "num_accepted_tokens": torch.tensor([1]),
                "spec_query_len": 2,
                "conv_state": torch.zeros(3, 2, c),
            },
        ),
        (
            ValueError,
            {
                "mode": "spec",
                "num_accepted_tokens": torch.tensor([], dtype=torch.long),
                "spec_query_len": 2,
            },
        ),
        (
            ValueError,
            {
                "mode": "spec",
                "num_accepted_tokens": torch.tensor([1]),
                "spec_query_len": 2,
                "query_start_loc": torch.tensor([0]),
            },
        ),
        (
            ValueError,
            {
                "mode": "spec",
                "state_indices": torch.tensor([1, 1]),
                "query_start_loc": torch.tensor([0, 1, 2]),
                "num_accepted_tokens": torch.tensor([1, 1]),
                "spec_query_len": 2,
            },
        ),
        (NotImplementedError, {"mode": "decode", "num_accepted_tokens": torch.tensor([1])}),
        (NotImplementedError, {"mode": "decode", "spec_query_len": 4}),
        (ValueError, {"mode": "bogus"}),
        (ValueError, {"query_start_loc": None}),
        (ValueError, {"has_initial_states": None}),
        (ValueError, {"query_start_loc": torch.tensor([0])}),
        (ValueError, {"query_start_loc": torch.tensor([1, 2])}),
        (ValueError, {"query_start_loc": torch.tensor([0, 3])}),
        (ValueError, {"conv_state": torch.zeros(3, 1, c)}),
        (ValueError, {"residual": torch.randn(2, c + 1)}),
        (ValueError, {"outer_residual": torch.randn(2, c + 1)}),
        (ValueError, {"conv_weights": torch.randn(c + 1, k)}),
        (ValueError, {"conv_state": torch.zeros(3, 4, c + 1)}),
        (ValueError, {"token_indices": torch.tensor([5, 0])}),
        (ValueError, {"mode": "decode", "state_indices": torch.tensor([], dtype=torch.long)}),
        (ValueError, {"state_indices": torch.tensor([99]), "has_initial_states": torch.tensor([True])}),
        (
            ValueError,
            {
                "state_indices": torch.tensor([1, 1]),
                "query_start_loc": torch.tensor([0, 1, 2]),
                "has_initial_states": torch.tensor([True, True]),
            },
        ),
    ]:
        with pytest.raises(exc):
            call(**kw)
    call(mode="decode", inputs=torch.randn(1, c), residual=torch.randn(1, c), state_indices=torch.tensor([NULL]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
