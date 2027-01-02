# SPDX-License-Identifier: Apache-2.0
"""Route snapshot agreement: exact experts, tolerant weights, tied slot order."""

import pytest
import torch
from tools import ri_int8_910a as ri


def bits(*values):
    """FP16 bit patterns, as the snapshots carry them."""
    return torch.tensor(values, dtype=torch.float16).view(torch.int16).tolist()


BASE_IDS = [190, 48, 242, 248, 21, 227, 226, 53]
BASE = bits(0.2039, 0.1462, 0.0996, 0.0899, 0.0835, 0.0784, 0.0610, 0.0574)


def tag(ids=(BASE_IDS,), weights=(BASE,)):
    return ri.RouteTag([list(row) for row in ids], [list(row) for row in weights])


def shifted(index, units):
    row = torch.tensor(BASE, dtype=torch.int16).clone()
    row[index] += units
    return (row.tolist(),)


def test_identical_snapshots_agree():
    assert tag() == tag()
    assert not (tag() != tag())


@pytest.mark.parametrize("units", [1, 2, 8, ri.ROUTE_ULPS])
def test_weights_within_the_accepted_distance_agree(units):
    assert tag() == tag(weights=shifted(0, units))


@pytest.mark.parametrize("units", [ri.ROUTE_ULPS + 1, 256, 4096])
def test_weights_beyond_the_accepted_distance_disagree(units):
    assert tag() != tag(weights=shifted(0, units))


def test_a_different_expert_disagrees():
    ids = list(BASE_IDS)
    ids[1] = 49
    assert tag() != tag(ids=(ids,))


def test_a_missing_or_extra_slot_disagrees():
    assert tag() != tag(ids=((*BASE_IDS, 96),), weights=((*BASE, *bits(0.5)),))
    assert tag() != tag(ids=(BASE_IDS, BASE_IDS), weights=(BASE, BASE))


def test_tied_slots_may_swap_order():
    ids, weights = list(BASE_IDS), list(BASE)
    ids[2], ids[3] = ids[3], ids[2]
    weights[2], weights[3] = weights[3], weights[2]
    assert tag() == tag(ids=(ids,), weights=(weights,))


def test_a_weight_that_moved_to_another_expert_disagrees():
    ids = list(BASE_IDS)
    ids[2], ids[3] = ids[3], ids[2]
    assert tag() != tag(ids=(ids,))


def test_opposite_signs_and_non_finite_values_disagree():
    negative = list(BASE)
    negative[0] = bits(-0.2039)[0]
    assert tag() != tag(weights=(negative,))
    infinite = list(BASE)
    infinite[0] = bits(float("inf"))[0]
    assert tag() != tag(weights=(infinite,))
    assert tag(weights=(infinite,)) == tag(weights=(infinite,))


def test_signed_zeros_agree():
    zero, signed = list(BASE), list(BASE)
    zero[0], signed[0] = bits(0.0)[0], bits(-0.0)[0]
    assert tag(weights=(zero,)) == tag(weights=(signed,))


def test_rows_of_unequal_length_are_rejected():
    with pytest.raises(ValueError):
        ri.RouteTag([[1, 2]], [bits(0.5)])
