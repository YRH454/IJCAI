"""Mine evidence-conditioned positives, then train on the sparse region/fact graph."""

from dataclasses import dataclass
from typing import Hashable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Edge:
    region: int
    fact: int
    head: str
    whole_anchor: bool = False


@dataclass(frozen=True)
class Match:
    edge: Edge
    region_to_fact: float
    fact_to_region: float

    @property
    def confidence(self) -> float:
        return (self.region_to_fact * self.fact_to_region) ** 0.5


def _midranks(a: Tensor, b: Tensor, rows: Tensor, cols: Tensor, chunk: int) -> Tensor:
    """Rank a certified score within its query's *entire* opposite bank."""
    out = a.new_empty(len(rows))
    for start in range(0, len(a), chunk):
        use = (rows >= start) & (rows < start + chunk)
        if not use.any():
            continue
        logits = a[start:start + chunk] @ b.T
        ordered = logits.sort(dim=1).values.contiguous()
        r = rows[use] - start
        scores = logits[r, cols[use]]
        # searchsorted takes a rectangular grid; padding at +inf is never read.
        # Group certified lookups by query to avoid duplicating a full bank per edge.
        order = r.argsort(stable=True)
        rr = r[order]
        count = torch.bincount(rr, minlength=len(ordered))
        start_at = count.cumsum(0) - count
        pos = torch.arange(len(rr), device=a.device) - start_at[rr]
        values = logits.new_full((len(ordered), int(count.max())), float("inf"))
        values[rr, pos] = scores[order]
        low = torch.searchsorted(ordered, values, right=False)
        high = torch.searchsorted(ordered, values, right=True)
        ranks = (low[rr, pos] + high[rr, pos]) / (2 * len(b))
        v = torch.empty_like(scores)
        v[order] = ranks
        out[use] = v
    return out


@torch.no_grad()
def reciprocal_matches(
    regions: Tensor, facts: Tensor, certified: Sequence[Edge], *,
    min_percentile: float = 0.70, chunk: int = 256,
) -> list[Match]:
    """Keep certified edges above the threshold in both retrieval directions.

    Independent certificates define the only possible positives. Identical text
    is represented by one fact index and may have multiple supported regions.
    """
    if not 0.5 < min_percentile < 1 or chunk <= 0:
        raise ValueError("a percentile in (0.5, 1) and positive chunk are required")
    if regions.ndim != 2 or facts.ndim != 2 or regions.size(1) != facts.size(1):
        raise ValueError("region/fact embeddings must share their feature dimension")
    if regions.device != facts.device:
        raise ValueError("region/fact embeddings must be on the same device")
    if not certified:
        return []
    pairs = [(p.region, p.fact) for p in certified]
    if len(set(pairs)) != len(pairs):
        raise ValueError("deduplicate certified edges before matching")
    if any(not (0 <= r < len(regions) and 0 <= f < len(facts)) for r, f in pairs):
        raise ValueError("certificate points outside the embedding banks")
    if not all(bool(torch.isfinite(x).all()) and bool((x.float().norm(dim=1) > 0).all())
               for x in (regions, facts)):
        raise ValueError("embeddings must be finite and nonzero")
    r, f = torch.tensor(pairs, device=regions.device, dtype=torch.long).T
    u, t = (F.normalize(x.float(), dim=1) for x in (regions, facts))
    forward = _midranks(u, t, r, f, chunk)
    reverse = _midranks(t, u, f, r, chunk)
    return [Match(e, a, b) for e, a, b in zip(certified, forward.tolist(), reverse.tolist())
            if min(a, b) >= min_percentile]


def covered_scenes(
    region_owners: Sequence[Hashable],
    certified: Sequence[Edge],
    matches: Sequence[Match],
    scene_candidates: Sequence[Hashable],
) -> set[Hashable]:
    """A prior audited caption is allowed only if its complete certificate survives.

    The caller must only nominate captions composed from the certificate and
    whose facts were checked for independence. Partial evidence stays local.
    """
    kept = {m.edge for m in matches}
    by_owner: dict[Hashable, list[Edge]] = {}
    for e in certified:
        by_owner.setdefault(region_owners[e.region], []).append(e)
    out = set()
    for owner in scene_candidates:
        es = by_owner.get(owner, ())
        if (len({e.head for e in es}) >= 2 and any(e.whole_anchor for e in es)
                and all(e in kept for e in es)):
            out.add(owner)
    return out


def regional_loss(regions: Tensor, facts: Tensor, mass: Tensor, scale: Tensor) -> Tensor:
    """Bidirectional soft cross-entropy on a certified sparse incidence matrix.

    Normalize target mass separately per query/direction. No unknown edge gains
    positive mass. Each training query must have at least one positive.
    """
    if mass.shape != (len(regions), len(facts)) or not len(regions) or not len(facts):
        raise ValueError("mass must be a nonempty region by fact matrix")
    row, col = mass.sum(1, keepdim=True), mass.sum(0, keepdim=True)
    if not bool((mass >= 0).all() & torch.isfinite(mass).all()
                & (row > 0).all() & (col > 0).all()):
        raise ValueError("mass must be finite and every query must have a positive")
    z = (regions.float() @ facts.float().T) * scale
    return -0.5 * (((mass / row) * z.log_softmax(1)).sum(1).mean()
                   + ((mass / col) * z.log_softmax(0)).sum(0).mean())
