"""Metrics against examples computed by hand (log2 3 = 1.58496, log2 4 = 2, log2 5 = 2.32193)."""

import pytest

from rag.eval.metrics import (
    first_rank,
    ndcg_at,
    percentile,
    recall_at,
    reciprocal_rank,
)

NONE: frozenset[int] = frozenset()
A, B = frozenset({0}), frozenset({1})


def test_two_items_found_at_ranks_two_and_four() -> None:
    found = [NONE, A, NONE, B, NONE]
    assert recall_at(found, 2, 10) == 1.0
    assert recall_at(found, 2, 3) == 0.5
    assert reciprocal_rank(found, 10) == 0.5
    assert first_rank(found) == 2
    # DCG = 1/log2(3) + 1/log2(5) = 0.630930 + 0.430677 = 1.061606
    # IDCG = 1 + 1/log2(3) = 1.630930
    assert ndcg_at(found, 2, 10) == pytest.approx(1.061606 / 1.630930, abs=1e-6)
    assert ndcg_at(found, 2, 10) == pytest.approx(0.650921, abs=1e-6)


def test_an_item_gains_once() -> None:
    found = [A, A, B]  # the second hit shows the same passage again
    # DCG = 1 + 0 + 1/log2(4) = 1.5; IDCG = 1.630930
    assert ndcg_at(found, 2, 10) == pytest.approx(0.919721, abs=1e-6)
    assert recall_at(found, 2, 2) == 0.5
    assert reciprocal_rank(found, 10) == 1.0


def test_a_hit_with_two_items_leaves_the_other_to_a_later_hit() -> None:
    # Rank 1 shows both items and rank 2 only the first: both ranks gain (1 + 0.630930),
    # which is the ideal 1.630930. Giving rank 1 the first item would leave rank 2 nothing.
    found = [frozenset({0, 1}), A]
    assert ndcg_at(found, 2, 10) == pytest.approx(1.0)
    assert recall_at(found, 2, 1) == 1.0


def test_items_are_moved_along_a_chain() -> None:
    # Rank 1 {0, 1}, rank 2 {1, 2}, rank 3 {0}: every rank can gain with 0→3, 1→1, 2→2.
    found = [frozenset({0, 1}), frozenset({1, 2}), A]
    assert ndcg_at(found, 3, 10) == pytest.approx(1.0)


def test_nothing_found() -> None:
    found = [NONE, NONE]
    assert (recall_at(found, 1, 10), reciprocal_rank(found, 10), ndcg_at(found, 1, 10)) == (
        0.0,
        0.0,
        0.0,
    )
    assert first_rank(found) is None
    assert first_rank([]) is None


def test_more_relevant_items_than_k() -> None:
    found = [frozenset({i}) for i in range(10)]
    assert recall_at(found, 12, 10) == pytest.approx(10 / 12)
    assert ndcg_at(found, 12, 10) == pytest.approx(1.0)  # the ideal has only 10 ranks too


def test_hits_past_k_do_not_count() -> None:
    found = [NONE] * 10 + [A]
    assert reciprocal_rank(found, 10) == 0.0
    assert ndcg_at(found, 1, 10) == 0.0
    assert recall_at(found, 1, 10) == 0.0
    assert recall_at(found, 1, 11) == 1.0
    assert first_rank(found) == 11


def test_k_shorter_than_the_hits() -> None:
    found = [NONE, NONE, A]
    assert ndcg_at(found, 1, 2) == 0.0
    # 1/log2(4) = 0.5; IDCG = 1
    assert ndcg_at(found, 1, 3) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([40.0, 10.0, 30.0, 20.0], 50, 20.0),  # ceil(0.5·4) = 2nd
        ([40.0, 10.0, 30.0, 20.0], 95, 40.0),  # ceil(0.95·4) = 4th
        ([float(v) for v in range(1, 21)], 95, 19.0),  # ceil(0.95·20) = 19th
        ([float(v) for v in range(1, 21)], 50, 10.0),
        ([7.0], 95, 7.0),
        ([7.0, 3.0], 1, 3.0),
    ],
)
def test_nearest_rank_percentile(values: list[float], p: float, expected: float) -> None:
    assert percentile(values, p) == expected


def test_percentile_of_nothing() -> None:
    with pytest.raises(ValueError, match="no values"):
        percentile([], 50)
