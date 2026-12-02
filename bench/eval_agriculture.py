"""Original-pair ranks with deterministic gallery-ID tie breaking."""
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)

def rank_rows(scores, gallery_ids):
    """Diagonal original-pair ranks; use lexical gallery ID to break score ties."""
    gallery = np.asarray(gallery_ids, dtype=str)
    scores = np.asarray(scores)
    require(scores.shape == (len(gallery), len(gallery)) and len(gallery) > 0
            and len(set(gallery_ids)) == len(gallery) and np.isfinite(scores).all(),
            'Invalid aligned square score matrix or gallery IDs')
    ranks, top10 = [], []
    for i, row in enumerate(scores):
        # Match the legacy native.stable_order float64 sort, score then ID.
        order = np.lexsort((gallery, -row.astype(np.float64)))
        ranks.append(int(np.flatnonzero(order == i)[0]) + 1)
        top10.append(gallery[order[:10]].tolist())
    return {'ranks': ranks, 'top10': top10}

def score_ranks(result):
    ranks = result['ranks']
    require(bool(ranks) and all(1 <= r <= len(ranks) for r in ranks), 'Invalid original-pair ranks')
    return {**{f'R@{k}': sum(r <= k for r in ranks) / len(ranks) for k in (1, 5, 10)},
            'MRR': sum(1.0 / r for r in ranks) / len(ranks)}
