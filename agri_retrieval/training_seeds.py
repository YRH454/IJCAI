"""Training randomness only; the visible labels and pseudo-caption mapping stay fixed."""
import hashlib
import json
import random

NEW_SEEDS = (202612014, 202612015, 202612016)


def order_hash(batches):
    h = hashlib.sha256()
    for batch in batches:
        h.update(json.dumps(batch, separators=(",", ":")).encode("ascii") + b"\n")
    return h.hexdigest()


def agricultural_order(plan, seed, n):
    """Replay recorded orders verbatim. Derive new ones only after validating the recipe."""
    locked = plan["l_schedule"]
    if str(seed) in locked:
        return locked[str(seed)]
    if seed not in NEW_SEEDS or n != 732 or plan["steps"] != 84:
        raise ValueError("Not a registered repeat of the agricultural protocol")

    def generate(s):
        rng, batches = random.Random(s + 100), []
        while len(batches) < plan["steps"]:
            perm = list(range(n))
            rng.shuffle(perm)
            batches.extend(perm[j:j+128] for j in range(0, n, 128))
        return batches[:plan["steps"]]

    if not locked or any(generate(int(s)) != batches for s, batches in locked.items()):
        raise ValueError("Cannot reproduce the archived labeled schedules")
    return generate(seed)
