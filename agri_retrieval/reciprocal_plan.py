"""Freeze a reciprocal plan from already verified train-only features.

Run as: python -m agri_retrieval.reciprocal_plan certificates.json embeddings.pt plan.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .reciprocal_evidence import Edge, covered_scenes, reciprocal_matches


def match_plan(certificates, embeddings, *, percentile=0.70):
    owners = certificates["region_owners"]
    inputs = certificates["edges"]
    candidates = certificates.get("scene_candidates", [])
    rv, tv = embeddings["regions"], embeddings["facts"]
    if certificates["split"] != "train" or len(owners) != len(rv):
        raise ValueError("one training owner per region embedding is required")
    if not all(isinstance(owner, str) and owner for owner in owners + candidates):
        raise ValueError("owner IDs must be nonempty strings")
    if not set(candidates).issubset(owners):
        raise ValueError("a candidate caption has no certified region owner")
    edges = [Edge(**row) for row in inputs]
    matches = reciprocal_matches(rv, tv, edges, min_percentile=percentile)
    keep = covered_scenes(owners, edges, matches, candidates)
    index = {e: i for i, e in enumerate(edges)}
    return {
        "split": "train",
        "percentile": percentile,
        "scene_owners": sorted(keep),
        "matches": [{"certificate": index[m.edge], "region": m.edge.region,
                     "fact": m.edge.fact, "region_to_fact": m.region_to_fact,
                     "fact_to_region": m.fact_to_region, "mass": m.confidence}
                    for m in matches],
        "counts": {"certified_edges": len(edges), "retained_edges": len(matches),
                   "retained_images": len({owners[m.edge.region] for m in matches}),
                   "scene_images": len(keep)},
    }


def sha256(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(data)
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("certificates", type=Path)
    p.add_argument("embeddings", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--percentile", type=float, default=0.70)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.output.exists():
        p.error("output already exists; use a new path")
    c = json.loads(a.certificates.read_text(encoding="utf-8-sig"))
    pack = torch.load(a.embeddings, map_location=a.device, weights_only=True)
    result = match_plan(c, pack, percentile=a.percentile)
    result["source_sha256"] = {k: sha256(v) for k, v in
                               (("certificates", a.certificates), ("embeddings", a.embeddings))}
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(result["counts"])


if __name__ == "__main__":
    main()
