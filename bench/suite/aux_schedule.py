"""An explicitly sparse, shared schedule for low-coverage diagnostic runs."""
from collections import defaultdict
import heapq
from random import Random


SPARSE = "sparse_once_evenly_spaced_v1"


def sparse_order(signatures, seed, steps):
    """Use every pair once, maximizing distinct-caption batches up to `steps`."""
    rng = Random(seed + 4000)
    groups = defaultdict(list)
    indices = list(range(len(signatures)))
    rng.shuffle(indices)
    for i in indices:
        groups[signatures[i]].append(i)
    buckets = list(groups.values())
    majority = max(map(len, buckets), default=0)
    active = min(len(signatures) // 2, len(signatures) - majority)
    if not 0 < active < steps:
        raise ValueError("Sparse diagnostic requires at least one and fewer than all active steps")
    heap = [(-len(b), j) for j, b in enumerate(buckets)]
    heapq.heapify(heap)
    batches = []
    for _ in range(active):
        ns = [heapq.heappop(heap) for _ in range(2)]
        batches.append([buckets[j].pop() for _, j in ns])
        for count, j in ns:
            if count < -1:
                heapq.heappush(heap, (count + 1, j))
    remainder = [i for b in buckets for i in b]
    rng.shuffle(remainder)
    for i, index in enumerate(remainder):
        batches[i % active].append(index)
    order = [[] for _ in range(steps)]
    for j, batch in enumerate(batches):
        rng.shuffle(batch)
        order[(2 * j + 1) * steps // (2 * active)] = batch
    return order
