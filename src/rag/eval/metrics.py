"""Ranking metrics over one query's hits, and latency percentiles.

Every metric takes `found`: for each hit in rank order, the indexes of the `relevant` items it
matches. Each relevant item counts once:
- Recall@k: the share of relevant items matched by some hit in the top k;
- RR@k (averaged into MRR): 1 / the rank of the first hit that matches anything, 0 past k;
- nDCG@k with binary gain: a hit gains 1 when it can be given a relevant item no earlier hit
  holds. Items go to hits so that as many early hits as possible gain (a hit that matches two
  items does not take the only item a later hit matches), and the ideal ranking puts one item
  at each of the first min(|relevant|, k) ranks.
"""

import math
from collections.abc import Sequence

Found = Sequence[frozenset[int]]


def recall_at(found: Found, relevant: int, k: int) -> float:
    """Share of the `relevant` items that some hit in the top `k` matches."""
    seen: set[int] = set()
    for items in found[:k]:
        seen |= items
    return len(seen) / relevant


def reciprocal_rank(found: Found, k: int) -> float:
    """1 / the rank of the first hit in the top `k` that matches any item; 0 if none does."""
    for rank, items in enumerate(found[:k], start=1):
        if items:
            return 1 / rank
    return 0.0


def first_rank(found: Found) -> int | None:
    """The rank of the first hit that matches any item, in all the hits."""
    return next((rank for rank, items in enumerate(found, start=1) if items), None)


def ndcg_at(found: Found, relevant: int, k: int) -> float:
    """nDCG@k with binary gain; each relevant item gives gain to at most one hit."""
    holder: dict[int, int] = {}  # item -> the rank that holds it
    dcg = 0.0
    for rank in range(1, min(k, len(found)) + 1):
        if _assign(rank, found, holder, set()):
            dcg += 1 / math.log2(rank + 1)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(relevant, k) + 1))
    return dcg / ideal


def _assign(rank: int, found: Found, holder: dict[int, int], visited: set[int]) -> bool:
    """Give the hit at `rank` an item, moving earlier hits to other items if needed.

    The augmenting path of bipartite matching: hits that already gain keep gaining, so taking
    the ranks in order maximises the gain of the earliest ranks, which is what DCG rewards.
    """
    for item in found[rank - 1]:
        if item in visited:
            continue
        visited.add(item)
        other = holder.get(item)
        if other is None or _assign(other, found, holder, visited):
            holder[item] = rank
            return True
    return False


def percentile(values: Sequence[float], p: float) -> float:
    """The nearest-rank percentile: the smallest value with at least p % of the values at or
    below it."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)), 1) - 1]
