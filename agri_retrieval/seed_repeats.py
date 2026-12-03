"""Read-only plan, or explicitly fit/evaluate one arm of a SigLIP 2 length-mapping repeat."""
import argparse
import hashlib
import json
from itertools import islice
import os
from pathlib import Path

from .training_seeds import NEW_SEEDS, order_hash

MODEL_SHA = "6125cacc01fa93bdc98a0c5101cefcd69b2ed1f8ab4f38d86f4ad5984f5dc863"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("plan", "fit-l", "fit-u", "dev-l", "dev-u"))
    ap.add_argument("dataset", choices=("rsitmd", "rsicd", "flickr30k"))
    ap.add_argument("--root", type=Path, required=True, help="Private historical main-run directory")
    ap.add_argument("--seed", type=int, choices=NEW_SEEDS)
    ap.add_argument("--models", type=Path, help="Local root containing siglip2/")
    ap.add_argument("--deadline", help="Authorized ISO datetime with timezone")
    a = ap.parse_args()
    if a.stage != "plan" and (a.seed is None or a.models is None or not a.deadline):
        ap.error("fit/dev requires --seed, --models and --deadline")
    r, ds = a.root.resolve(strict=True), a.dataset
    src = r/"scene_length_v1"/ds
    arm = "supervised" if a.stage.endswith("-l") else "paired"
    def dest(s, which):
        return r/"scene_length_seed_repeats"/f"seed_{s}"/which
    out = dest(a.seed, arm)
    os.environ.update(REGION_RUN=str(out), RETRIEVAL_BENCH_DIR=str(r/"public_suite_20261202"),
                      REGION_PREVIOUS=str(r/"cross_region_transfer_v1"), REGION_V2=str(r/"cross_region_transfer_v2"),
                      REGION_V3=str(r/"cross_region_transfer_v3"), REGION_MODELS=str(a.models or r),
                      REGION_DEADLINE=a.deadline or "2000-01-01T00:00:00+00:00", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from .transfer_v2_fit import L_BATCH, orders
    base = read(r/"cross_region_labeled_only"/ds/"siglip2_fit.json")
    inp, protocol = read(src/"input.json"), read(src/"fit_protocol.json")
    l = inp["l"]
    if not (read(src/"training_decision.json")["train"] and base["seed"] == protocol["seed"] == 20261203
            and base["train_manifest"] == inp["source"] == protocol["source"]
            and base["steps"] == protocol["steps"] and base["labels"] == len(l)
            and sha(src/"verified_sets.json") == protocol["mapping_sha256"]
            and read(r/"cross_region_labeled_only"/ds/"input.json")["l"] == l):
        raise ValueError("Reference split, mapping or training budget differs")
    def digest(s):
        return order_hash(islice(orders(len(l), L_BATCH, s), base["steps"]))
    if digest(base["seed"]) != base["ordered_l_batches_sha256"]:
        raise ValueError("The sampler no longer reproduces the historical order")
    for s in ([a.seed] if a.seed is not None else NEW_SEEDS):
        print(f"{ds} seed={s} L={len(l)} U={protocol['pseudo_images']} steps={base['steps']} "
              f"mapping={protocol['mapping_sha256']} labeled_order={digest(s)} "
              f"arms={dest(s, 'supervised')},{dest(s, 'paired')}")
    if a.stage == "plan":
        return
    from .transfer_data import check
    from . import transfer_labeled_only as lo
    from . import scene_set_fit as joint
    import torch
    check()
    if sha(a.models/"siglip2"/"model.safetensors") != MODEL_SHA:
        raise ValueError("Incorrect starting checkpoint for these cached visual prefixes")
    torch.set_num_threads(4)
    d = out/ds
    def verify_receipt(path, expected):
        rec = read(path/"siglip2_fit.json")
        if not (rec["seed"] == a.seed and rec["train_objective"] == expected and
                rec["steps"] == base["steps"] and rec["ordered_l_batches_sha256"] == digest(a.seed) and
                rec["train_manifest"] == inp["source"] and rec["trainable"] == base["trainable"]):
            raise ValueError("Mismatched paired run receipt")
        if expected != "labeled_only" and read(path/"fit_protocol.json")["mapping_sha256"] != protocol["mapping_sha256"]:
            raise ValueError("Pseudo-pair mapping differs")
    objective = "labeled_only" if arm == "supervised" else "l_global+u_set+u_crop"
    if a.stage == "fit-l":
        lo.fit(ds, seed=a.seed)
    elif a.stage == "fit-u":
        labeled = dest(a.seed, "supervised")/ds
        verify_receipt(labeled, "labeled_only")
        joint.fit(ds, seed=a.seed, frozen_dir=src, labeled_dir=labeled)
    verify_receipt(d, objective)
    if a.stage.startswith("dev"):
        from .transfer_v2_eval import evaluate
        lo.copy_validation_regions(ds, lo.V3)
        evaluate(ds, "siglip2", labeled_only=arm=="supervised")
        dev = read(d/"siglip2_dev.json")
        if dev["seed"] != a.seed or dev["split"] != "validation" or dev["test_used"]:
            raise ValueError("Wrong evaluation receipt")


if __name__ == "__main__":
    main()
