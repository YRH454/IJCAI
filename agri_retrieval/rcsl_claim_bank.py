"""Offline selection of certificates from frozen FG-CLIP 2 training-crop scores."""
from collections import Counter
import math

import numpy as np

from .rcsl_candidates import Local

FLOOR, MARGIN, COMPARISON, RANK = .122, .010, .004, 12


def claim_weights(captions, size):
    """IDF-like weights on the literal spans of the visible captions."""
    if not captions:
        raise ValueError("a visible caption pool is required")
    counts = Counter(i for cap in captions for i in cap.atoms)
    n = len(captions)
    return [.55 + .45 * math.log((n + 1) / (counts[i] + 1)) / math.log(n + 1)
            for i in range(size)]


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((p[2] - p[0]) * (p[3] - p[1]) for p in (a, b))
    return inter / (area - inter) if area > inter else 0.


def certify(boxes, scores, main_columns, comparisons, licensed, *, colors=(),
            color_fraction=None, prior=()):
    """Return the highest-confidence certificate for each supported phrase.

    boxes[0] is the full image; other boxes are normalized xyxy proposals.
    scores[box, prompt] holds frozen cosines. For each phrase, comparisons
    supplies (parent_columns, rival_columns). All index spaces are train-only.
    prior entries (phrase, box, local_margin) must be independently verified
    and traceable to a literal span in the visible donor pool.
    """
    scores = np.asarray(scores)
    n = len(main_columns)
    if (not len(boxes) or scores.ndim != 2 or len(boxes) != len(scores)
            or len(comparisons) != n or not np.isfinite(scores).all()):
        raise ValueError("expected finite scores for each image view and prompt")
    if any(len(b) != 4 or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1)
           for b in boxes):
        raise ValueError("expected nonempty normalized xyxy boxes")
    raw = scores[:, list(main_columns)]
    licensed, colors = set(licensed), set(colors)
    best = {}

    def retain(i, box, confidence):
        if i not in best or best[i].confidence < confidence:
            best[i] = Local(tuple(box), confidence)

    for b, box in enumerate(boxes[1:], 1):
        far = [j for j in range(1, len(boxes)) if j != b and iou(box, boxes[j]) < .20]
        local = raw[b] - (raw[far].mean(0) if far else raw[0])
        for i in np.argsort(-raw[b], kind="stable")[:RANK]:
            v, adv = float(raw[b, i]), float(local[i])
            if i not in licensed or raw[b, i] < FLOOR or local[i] < MARGIN:
                continue
            if any(len(cols) and v < scores[b, list(cols)].max() + COMPARISON
                   for cols in comparisons[i]):
                continue
            if i in colors and (color_fraction is None or not color_fraction(b, i) >= .07):
                continue
            confidence = .55 + .25 * min(1., (adv - MARGIN) / .055) + .20 * min(1., (v - FLOOR) / .09)
            retain(int(i), box, confidence)
    for i, box, local_margin in prior:
        if i in licensed:
            retain(i, box, .78 + .16 * min(1., local_margin / .085))
    return best
