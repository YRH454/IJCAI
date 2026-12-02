"""Frozen FG-CLIP 2 head adaptation and two-direction RSITMD retrieval."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

from external_data import (
    _spans, build_portable_captions, encode_text_prefix, load_external_manifests, prepare_external,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DATA = HERE / "external_rsitmd" / "prepared"
BASE_HELPER = HERE / "runtime.py"
SEEDS = (202612011, 202612012, 202612013)
ARMS = ("supervised", "hard_pl", "caption_ot", "ours_portable")
STEPS = 84
L_BATCH = 128
AUX_RATIO = 0.36
N_L = 344
N_U = 3091
METRICS = ("R@1", "R@5", "R@10", "MRR")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as fp:
        return [json.loads(x) for x in fp if x.strip()]


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value, *, lines=False):
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        if lines:
            for row in value:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
    tmp.replace(path)


def save(torch, path, payload, *, stream=False):
    tmp = path.with_name(path.name + ".partial")
    if stream:
        # The torch Windows path writer can wrap its position for caches above 2 GiB.
        with tmp.open("wb") as f:
            torch.save(payload, f)
    else:
        torch.save(payload, tmp)
    tmp.replace(path)


def train_guard(prepared):
    blocked_dirs = tuple(os.path.normcase(str((prepared / k).resolve())) for k in ("audit", "evaluation"))
    blocked_zip = os.path.normcase(str((prepared.parent / "RSITMD.zip").resolve()))

    def check(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if path == blocked_zip or any(path == d or path.startswith(d + os.sep) for d in blocked_dirs):
                raise PermissionError(f"External annotation scope blocks: {path}")

    sys.addaudithook(check)


def base_runtime():
    spec = importlib.util.spec_from_file_location("external_fgclip2_runtime", BASE_HELPER)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime


def base_model():
    import torch

    checked(torch.cuda.is_available(), "FG-CLIP 2 production runs require CUDA; use smoke for CPU checks")
    torch.set_num_threads(4)
    runtime = base_runtime()
    runtime.seed_all(SEEDS[0])
    model, processor, tokenizer, names = runtime.load_model()
    model.float().eval()
    state = model.state_dict()
    frozen = runtime.state_digest({k: v for k, v in state.items() if k not in names})
    start = runtime.state_digest(state)
    return torch, runtime, model, processor, tokenizer, names, frozen, start


def check_train(m):
    checked((len(m["l"]), len(m["u"])) == (N_L, N_U), "Frozen L/U sizes disagree")


def labeled_order(n, seed):
    rng, out = random.Random(seed + 100), []
    while len(out) < STEPS:
        order = list(range(n))
        rng.shuffle(order)
        out.extend([order[i:i + L_BATCH] for i in range(0, n, L_BATCH)])
    return out[:STEPS]


def pool_order(indices, seed, signature=None):
    # All U arms share the same selected images, order, and one visit per image.
    indices = list(indices)
    checked(len(indices) >= 2 * STEPS, f"Need at least {2 * STEPS} common U images for {STEPS} nondegenerate steps")
    rng = random.Random(seed + 4000)
    rng.shuffle(indices)
    if signature is None:
        return [indices[j * len(indices) // STEPS:(j + 1) * len(indices) // STEPS] for j in range(STEPS)]
    groups = defaultdict(list)
    for i in indices:
        groups[signature[i]].append(i)
    buckets = list(groups.values())
    heap = [(-len(b), j) for j, b in enumerate(buckets)]
    heapq.heapify(heap)
    out = []
    for _ in range(STEPS):
        checked(len(heap) >= 2, "Portable captions cannot supply one nondegenerate matched batch at every step")
        n1, j1 = heapq.heappop(heap)
        n2, j2 = heapq.heappop(heap)
        out.append([buckets[j1].pop(), buckets[j2].pop()])
        for n, j in ((n1, j1), (n2, j2)):
            if n + 1 < 0:
                heapq.heappush(heap, (n + 1, j))
    rest = [i for b in buckets for i in b]
    rng.shuffle(rest)
    lo = 0
    for j, batch in enumerate(out):
        n = (j + 1) * len(indices) // STEPS - j * len(indices) // STEPS - 2
        batch.extend(rest[lo:lo + n])
        rng.shuffle(batch)
        lo += n
    return out


def canonical(text):
    return " ".join(text.casefold().split()).rstrip(".!?")


def pack_path(cache, split):
    return cache / f"{split}_prefixes.pt"


def validate_portable(pairs, m):
    u = {r["image_id"]: r["image_path"] for r in m["u"]}
    l = {r["image_id"]: r for r in m["l"]}
    l_spans = {i: set(_spans(r["text"])) for i, r in l.items()}
    seen = set()
    for r in pairs:
        i = r["image_id"]
        caption = r["caption"]
        checked(i in u and i not in seen and u[i] == r["image"], "Portable row is outside isolated U")
        checked(isinstance(caption, str) and canonical(caption), "Invalid portable caption")
        checked(math.isfinite(r["weight"]) and 0 < r["weight"] <= 1, "Invalid portable row weight")
        e, donors = r["evidence"], r["evidence"]["donors"]
        checked(canonical(e["phrase"]) == canonical(caption), "Caption is not the traced donor phrase")
        donor_ids = {d["image_id"] for d in donors}
        checked(len(donor_ids) == len(donors) and len(donor_ids) >= 2, "Portable donors are not distinct")
        for d in donors:
            source = l.get(d["image_id"])
            checked(source is not None and source["caption_id"] == d["caption_id"]
                    and canonical(e["phrase"]) in l_spans[d["image_id"]], "Portable donor is outside visible L")
        seen.add(i)


def cache_prefix(prepared, cache, split, base, image_batch_size=16, *, build_portable=True):
    torch, _, model, processor, tokenizer, _, _, start = base
    cache.mkdir(parents=True, exist_ok=True)
    p = pack_path(cache, split)
    checked(not p.exists(), f"Prefix cache already exists: {p}")
    data = prepare_external(prepared, model, processor, tokenizer, torch, split=split, image_batch_size=image_batch_size)
    keys = ("image_ids", "hidden", "mask", "p0_images", "text_pool", "text_lengths", "p0_texts", "manifest_sha256")
    pack = {k: data[k] for k in keys}
    pack.update(split=split, initial_model_state_sha256=start, text_ids=[r["caption_id"] for r in data["text_rows"]])
    if split == "train":
        check_train(data)
        if build_portable:
            portable, audit = build_portable_captions(data, model, tokenizer, torch)
            validate_portable(portable, data)
            portable_path = cache / "portable_pairs.jsonl"
            checked(not portable_path.exists(), f"Portable input already frozen: {portable_path}")
            dump(portable_path, portable, lines=True)
            dump(cache / "portable_audit.json", {**audit, "pairs_sha256": sha(portable_path),
                                                 "input_hashes": data["manifest_sha256"], "p0_state_sha256": start,
                                                 "builder_sha256": sha(HERE / "external_data.py")})
    save(torch, p, pack, stream=True)
    dump(p.with_suffix(".json"), {"status": "complete", "split": split, "sha256": sha(p),
                                "input_hashes": data["manifest_sha256"],
                                "initial_model_state_sha256": start, "image_count": len(data["image_ids"]),
                                "text_count": len(data["text_rows"]),
                                "image_prefix_dtype": str(pack["hidden"].dtype),
                                "text_prefix_dtype": str(pack["text_pool"].dtype),
                                "text_max_tokens": max(pack["text_lengths"]),
                                "text_truncated": sum(x > 196 for x in pack["text_lengths"])})
    print(f"Cached {split}: {len(data['image_ids'])} images and {len(data['text_rows'])} texts", flush=True)


def load_prefix(cache, manifest, base):
    torch, *_, start = base
    split = manifest["split"]
    p = pack_path(cache, split)
    receipt = read(p.with_suffix(".json"))
    checked(receipt["status"] == "complete" and receipt["sha256"] == sha(p), "Expected a complete matching prefix pack")
    pack = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    checked(pack["initial_model_state_sha256"] == start and pack["split"] == split, "Wrong prefix model or split")
    checked(pack["manifest_sha256"] == manifest["manifest_sha256"] and pack["image_ids"] == manifest["image_ids"]
            and pack["text_ids"] == [r["caption_id"] for r in manifest["text_rows"]], "Prefix and input order differs")
    expected = torch.float16 if split == "train" else torch.float32
    checked(pack["hidden"].dtype == pack["text_pool"].dtype == expected, "Wrong cached prefix precision")
    checked(pack["hidden"].shape[:2] == pack["mask"].shape == (len(pack["image_ids"]), 256)
            and pack["text_pool"].shape == (len(pack["text_ids"]), 768), "Wrong cached prefix shape")
    return pack, receipt


def project_image(torch, model, pack, indices, *, amp):
    dev = next(model.parameters()).device
    x, mask = pack["hidden"][indices].to(dev), pack["mask"][indices].to(dev)
    with torch.autocast("cuda", dtype=torch.float16) if amp and dev.type == "cuda" else nullcontext():
        return torch.nn.functional.normalize(model.vision_model.head(x, mask).float(), dim=-1)


def project_text(torch, model, pool, indices, *, amp):
    dev = next(model.parameters()).device
    with torch.autocast("cuda", dtype=torch.float16) if amp and dev.type == "cuda" else nullcontext():
        return torch.nn.functional.normalize(model.longtext_head(pool[indices].to(dev)).float(), dim=-1)


def symmetric_loss(torch, iv, tx, scale, signature=None, weights=None):
    f = torch.nn.functional
    logits = (iv @ tx.T) * scale
    if signature is None:
        labels = torch.arange(len(iv), device=iv.device)
        return 0.5 * (f.cross_entropy(logits, labels) + f.cross_entropy(logits.T, labels))
    pos = logits.masked_fill(signature[:, None] != signature[None, :], -torch.inf)
    row = logits.logsumexp(1) - pos.logsumexp(1)
    col = logits.logsumexp(0) - pos.logsumexp(0)
    return (0.5 * (row + col) * weights).mean()


def grad_norm(torch, values):
    return math.sqrt(float(torch.stack([g.detach().float().square().sum() for g in values]).sum()))


def train_step(torch, model, pack, l_indices, l_images, aux, arm, optimizer, scaler, heads, params):
    optimizer.zero_grad(set_to_none=True)
    step_scale = scaler.get_scale()
    li = project_image(torch, model, pack, l_images, amp=True)
    lt = project_text(torch, model, pack["text_pool"], l_indices, amp=True)
    scale = model.logit_scale.float().exp()
    l_loss = symmetric_loss(torch, li, lt, scale)
    visited, a_loss, ratio = 0, None, None
    aux_grad = None
    if arm != "supervised":
        idx, u_images, portable_pool, signatures, weights = aux
        ui = project_image(torch, model, pack, u_images, amp=True)
        if arm == "ours_portable":
            ut = project_text(torch, model, portable_pool, idx, amp=True)
            raw = symmetric_loss(torch, ui, ut, scale.detach(), signatures[idx].to(ui.device), weights[idx].to(ui.device))
        else:
            from baseline_targets import caption_target_loss
            raw = caption_target_loss(ui, li.detach(), lt, scale.detach(), method=arm, iterations=10)[0]
        aux_grad = torch.autograd.grad(raw * step_scale, heads, retain_graph=arm != "ours_portable")
        aux_grad = [g.detach().float() / step_scale for g in aux_grad]
        a_loss, visited = float(raw.detach()), len(idx)
    scaler.scale(l_loss).backward()
    scaler.unscale_(optimizer)
    l_value = float(l_loss.detach())
    if aux_grad is not None:
        current = [p.grad.detach().float() for p in heads]
        sg, ag = grad_norm(torch, current), grad_norm(torch, aux_grad)
        checked(math.isfinite(sg) and math.isfinite(ag) and sg > 0 and ag > 0, "Auxiliary or supervised norm is invalid")
        gain = AUX_RATIO * sg / ag
        with torch.no_grad():
            for p, g in zip(heads, aux_grad):
                p.grad.add_(g, alpha=gain)
        ratio = gain * ag / sg
    checked(math.isfinite(l_value) and (a_loss is None or math.isfinite(a_loss)), "Nonfinite training loss")
    preclip = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    scaler.step(optimizer)
    scaler.update()
    checked(scaler.get_scale() >= step_scale, "Automatic mixed precision skipped a training step")
    return {"supervised_loss": l_value, "aux_loss": a_loss, "aux_ratio_preclip": ratio,
            "aux_visits": visited, "preclip": preclip}


def train(prepared, cache, run, arms):
    train_guard(prepared)
    m = load_external_manifests(prepared, split="train")
    check_train(m)
    checked(len(arms) == len(set(arms)) and "supervised" in arms, "A unique supervised arm is required")
    base = base_model()
    torch, runtime, model, _, tokenizer, names, frozen, start = base
    pack, receipt = load_prefix(cache, m, base)
    u_rows = m["u"]
    p0_ref, audit_ref = None, None
    portable_pool, signatures, weights = None, None, None
    if "ours_portable" in arms:
        portable_path = cache / "portable_pairs.jsonl"
        audit_path = cache / "portable_audit.json"
        audit, portable = read(audit_path), rows(portable_path)
        p0_ref, audit_ref = sha(portable_path), sha(audit_path)
        checked(audit["pairs_sha256"] == p0_ref and audit["p0_state_sha256"] == start
                and audit["paired_u"] == len(portable) and audit["input_hashes"] == m["manifest_sha256"]
                and audit["builder_sha256"] == sha(HERE / "external_data.py"),
                "Portable candidates do not match the frozen inputs")
        validate_portable(portable, m)
        portable.sort(key=lambda r: r["image_id"])
        u_rows = portable
        texts = [r["caption"] for r in portable]
        if len(texts) < 2 * STEPS:
            raise ValueError(f"Portable coverage {len(texts)}/{N_U} is too low for matched 84-step training")
        portable_pool, lengths, _ = encode_text_prefix(texts, model, tokenizer, torch, half_storage=True, amp=True)
        checked(max(lengths) <= 196, "A generated caption exceeds the fixed token limit")
        sig = {s: j for j, s in enumerate(sorted({canonical(x) for x in texts}))}
        signatures = torch.tensor([sig[canonical(x)] for x in texts])
        weights = torch.tensor([r["weight"] for r in portable])
    L = {s: labeled_order(N_L, s) for s in SEEDS}
    U = {s: pool_order(range(len(u_rows)), s, signatures.tolist() if signatures is not None else None)
         for s in SEEDS} if len(arms) > 1 else {}
    chosen_u_ids = [r["image_id"] for r in u_rows]
    l_image_idx = [m["image_index"][r["image_id"]] for r in m["l"]]
    u_image_idx = [m["image_index"][r["image_id"]] for r in u_rows]
    initial = {n: model.state_dict()[n].detach().cpu().clone() for n in names}
    params = [p for p in model.parameters() if p.requires_grad]
    heads = [p for n, p in model.named_parameters() if p.requires_grad and n != "logit_scale"]
    run.mkdir(exist_ok=True, parents=True)
    plan = dict(status="frozen_before_training", seeds=list(SEEDS), arms=list(arms), steps=STEPS, l_batch=L_BATCH,
                l_exposures=sum(map(len, L[SEEDS[0]])), candidate_u=N_U,
                matched_u_per_aux_arm=len(u_rows) if U else 0,
                matched_u_policy="portable accepted subset for all aux arms" if "ours_portable" in arms else "all legal U",
                l_order={str(s): b for s, b in L.items()}, u_order={str(s): b for s, b in U.items()},
                labeled_ids=[r["image_id"] for r in m["l"]], unlabeled_ids=chosen_u_ids if U else [],
                aux_preclip_gradient_ratio=AUX_RATIO, optimizer="AdamW", lr=1e-5, weight_decay=.01, clip_grad=1.0,
                aux_target="within-step labeled batch with detached current image features",
                caption_ot_iterations=10, portable_pair_loss="duplicate-caption multi-positive symmetric contrastive",
                initial_model_state_sha256=start, frozen_backbone_sha256=frozen, trainable_names=names,
                train_prefix_sha256=receipt["sha256"], train_manifests=m["manifest_sha256"],
                portable_pairs_sha256=p0_ref, portable_audit_sha256=audit_ref,
                fit_code_sha256=sha(Path(__file__)), external_data_sha256=sha(HERE / "external_data.py"),
                baseline_targets_sha256=sha(HERE / "baseline_targets.py"), test_used=False, hidden_u_text_used=False)
    plan_path = run / "plan.json"
    if plan_path.exists():
        checked(read(plan_path) == plan, "Resume refused: frozen plan differs")
    else:
        dump(plan_path, plan)
    plan_hash = sha(plan_path)
    results = {"status": "running", "plan_sha256": plan_hash, "seeds": list(SEEDS),
               "arms": {str(s): {} for s in SEEDS}}
    model.vision_model.head.train()
    model.longtext_head.train()
    for seed in SEEDS:
        for arm in arms:
            d = run / f"seed_{seed}" / arm
            ckpt = d / "trainable.pt"
            if (d / "summary.json").is_file():
                summary = read(d / "summary.json")
                checked(summary["status"] == "complete" and summary["plan_sha256"] == plan_hash
                        and summary["weight_sha256"] == sha(ckpt), "Invalid completed checkpoint")
            else:
                if d.exists():
                    d.rename(d.with_name(d.name + f".interrupted.{time.time_ns()}"))
                d.mkdir(parents=True)
                model.load_state_dict(initial, strict=False)
                runtime.seed_all(seed)
                opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01)
                scaler = torch.amp.GradScaler("cuda", init_scale=128.)
                logs, seen_l, t0 = [], 0, time.perf_counter()
                for j, l in enumerate(L[seed]):
                    u = U[seed][j] if arm != "supervised" else []
                    aux = (u, [u_image_idx[i] for i in u], portable_pool, signatures, weights)
                    record = train_step(torch, model, pack, l, [l_image_idx[i] for i in l], aux, arm, opt, scaler, heads, params)
                    seen_l += len(l)
                    logs.append(dict(step=j + 1, l_exposures=seen_l, **record))
                    if j == 0 or (j + 1) % 28 == 0:
                        print(f"{seed} {arm}: {j + 1}/{STEPS} in {time.perf_counter() - t0:.1f}s", flush=True)
                checked(seen_l == plan["l_exposures"] == 9632, "L exposure count changed")
                seen_u = sum(x["aux_visits"] for x in logs)
                checked(seen_u == (0 if arm == "supervised" else len(u_rows)), "Unexpected U visits")
                checked(runtime.state_digest({n: p for n, p in model.state_dict().items() if n not in names}) == frozen,
                        "A frozen FG-CLIP 2 tensor changed")
                tensors = {n: model.state_dict()[n].detach().cpu().clone() for n in names}
                save(torch, ckpt, dict(tensors=tensors, seed=seed, arm=arm, plan_sha256=plan_hash))
                dump(d / "steps.jsonl", logs, lines=True)
                summary = dict(status="complete", arm=arm, seed=seed, plan_sha256=plan_hash,
                               steps=STEPS, l_exposures=seen_l, u_visits=seen_u, weight_sha256=sha(ckpt),
                               elapsed_seconds=round(time.perf_counter() - t0, 2),
                               median_aux_ratio=statistics.median(x["aux_ratio_preclip"] for x in logs) if seen_u else None)
                dump(d / "summary.json", summary)
            results["arms"][str(seed)][arm] = summary
            dump(run / "run_manifest.json", results)
    results["status"] = "complete"
    dump(run / "run_manifest.json", results)


def rank_matrix(scores, query_ids, gallery_ids, positives):
    import numpy as np

    values = np.asarray(scores)
    checked(values.shape == (len(query_ids), len(gallery_ids)) and np.isfinite(values).all(), "Invalid retrieval scores")
    checked(len(set(query_ids)) == len(query_ids) and len(set(gallery_ids)) == len(gallery_ids), "Duplicate retrieval IDs")
    checked(len(query_ids) == len(positives), "Missing positive retrieval rows")
    labels = np.asarray(gallery_ids, dtype=str)
    inv = {x: i for i, x in enumerate(gallery_ids)}
    results = []
    for query_id, row, p in zip(query_ids, values, positives):
        order = np.lexsort((labels, -row.astype(np.float64)))
        mask = np.zeros(len(labels), dtype=bool)
        checked(bool(p) and all(x in inv for x in p), "Positive ID is not in the gallery")
        mask[[inv[x] for x in p]] = True
        first = int(np.flatnonzero(mask[order])[0]) + 1
        results.append({"query_id": query_id, "rank": first, "top10": labels[order[:10]].tolist()})
    return results


def retrieval_ranks(scores, image_rows, queries):
    ids = [i["image_id"] for i in image_rows]
    qids = [q["caption_id"] for q in queries]
    return {"T2I": rank_matrix(scores, qids, ids, [[q["image_id"]] for q in queries]),
            "I2T": rank_matrix(scores.T, ids, qids, [r["caption_ids"] for r in image_rows])}


def metric(rows):
    ranks = [r["rank"] for r in rows]
    return {**{f"R@{k}": statistics.mean(r <= k for r in ranks) for k in (1, 5, 10)},
            "MRR": statistics.mean(1 / r for r in ranks)}


def collect_metrics(by_seed, arms):
    stats = {}
    for arm in arms:
        stats[arm] = {}
        for d in ("T2I", "I2T"):
            stats[arm][d] = {}
            for k in METRICS:
                vals = [by_seed[str(s)][arm][d][k] for s in SEEDS]
                delta = [v - by_seed[str(s)]["supervised"][d][k] for v, s in zip(vals, SEEDS)]
                stats[arm][d][k] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals),
                                    "delta_mean": statistics.mean(delta), "delta_sd": statistics.stdev(delta)}
    return stats


def checkpoint_refs(run):
    plan_path, run_path = run / "plan.json", run / "run_manifest.json"
    plan, receipt = read(plan_path), read(run_path)
    h = sha(plan_path)
    checked(receipt["status"] == "complete" and receipt["plan_sha256"] == h
            and tuple(plan["seeds"]) == SEEDS and plan["steps"] == STEPS, "Training plan/checkpoints are not frozen and complete")
    refs = {}
    for s in SEEDS:
        refs[str(s)] = {}
        for arm in plan["arms"]:
            summary = receipt["arms"][str(s)][arm]
            p = run / f"seed_{s}" / arm / "trainable.pt"
            checked(summary["status"] == "complete" and summary["plan_sha256"] == h
                    and summary["weight_sha256"] == sha(p), f"Unverified checkpoint: {p}")
            refs[str(s)][arm] = {"path": str(p), "sha256": summary["weight_sha256"]}
    return plan, h, refs


def evaluate(prepared, cache, run, split, unlock, image_batch_size):
    plan, plan_hash, checkpoint_refs_by_seed = checkpoint_refs(run)
    out = run / split
    checked(not out.exists(), f"Evaluation result already exists: {out}")
    if split == "test":
        checked(unlock, "Test only opens after --unlock-test and a matching validation receipt")
        v = read(run / "validation" / "metrics.json")
        checked(v["status"] == "complete" and v["plan_sha256"] == plan_hash
                and v["checkpoints"] == checkpoint_refs_by_seed, "Test blocked until exact frozen run has completed validation")
    base = base_model()
    torch, _, model, _, _, names, frozen, start = base
    checked(plan["initial_model_state_sha256"] == start and plan["frozen_backbone_sha256"] == frozen
            and plan["trainable_names"] == names, "Evaluation model differs from training initial model")
    m = load_external_manifests(prepared, split=split)
    if not pack_path(cache, split).is_file():
        cache_prefix(prepared, cache, split, base, image_batch_size)
    pack, receipt = load_prefix(cache, m, base)
    ranks, metrics = {}, {}
    for seed, arms in checkpoint_refs_by_seed.items():
        ranks[seed], metrics[seed] = {}, {}
        for arm, ck in arms.items():
            w = torch.load(ck["path"], map_location="cpu", weights_only=True)
            checked(w["arm"] == arm and str(w["seed"]) == seed and w["plan_sha256"] == plan_hash
                    and set(w["tensors"]) == set(names), "Checkpoint overlay differs from run plan")
            res = model.load_state_dict(w["tensors"], strict=False)
            checked(not res.unexpected_keys and set(res.missing_keys) == set(model.state_dict()) - set(names),
                    "Overlay replaced non-head tensors")
            with torch.inference_mode():
                image = torch.cat([project_image(torch, model, pack, slice(i, i + 16), amp=False).cpu()
                                   for i in range(0, len(m["image_ids"]), 16)])
                txt = torch.cat([project_text(torch, model, pack["text_pool"], slice(i, i + 64), amp=False).cpu()
                                 for i in range(0, len(m["text_rows"]), 64)])
                scores = (txt @ image.T).numpy()
            ranks[seed][arm] = retrieval_ranks(scores, m["image_rows"], m["text_rows"])
            metrics[seed][arm] = {d: metric(rs) for d, rs in ranks[seed][arm].items()}
            print(seed, arm, split, metrics[seed][arm], flush=True)
    checked(plan_hash == sha(run / "plan.json"), "Run plan changed during evaluation")
    out.mkdir()
    dump(out / "rankings.json", ranks)
    dump(out / "metrics.json", dict(status="complete", split=split, test_evaluated=split == "test",
                                   plan_sha256=plan_hash, checkpoints=checkpoint_refs_by_seed,
                                   image_count=len(m["image_rows"]), text_count=len(m["text_rows"]),
                                   text_truncated=receipt["text_truncated"], prefix_sha256=receipt["sha256"],
                                   metric_units="fraction", tie_break="gallery ID lexical on exact score ties",
                                   positive_policy="T2I original-pair image; I2T first of five original captions",
                                   primary="T2I MRR", by_seed=metrics, aggregate=collect_metrics(metrics, plan["arms"]),
                                   ranking_sha256=sha(out / "rankings.json"), input_hashes=m["manifest_sha256"]))


def preflight(prepared):
    m = load_external_manifests(prepared, split="train")
    check_train(m)
    dev = load_external_manifests(prepared, split="validation")
    checked(len(dev["image_ids"]) == 856 and len(dev["text_rows"]) == 4280, "Validation split size differs")
    for s in SEEDS:
        l = labeled_order(N_L, s)
        checked(len(l) == STEPS and Counter(i for b in l for i in b) == {i: 28 for i in range(N_L)},
                "L orders do not expose all 344 images 28 times")
        u = pool_order(range(N_U), s)
        checked(sorted(i for b in u for i in b) == list(range(N_U)) and max(map(len, u)) - min(map(len, u)) <= 1,
                "U schedule is not exactly once and balanced")
    print("RSITMD inputs and 84-step orders valid: 344 L, 3,091 candidate U, 856 validation; test not opened")


def smoke(prepared):
    import numpy as np
    import torch

    preflight(prepared)
    # Exactly enough minority captions: a naive random U partition collapses many steps.
    signatures = [0] * 116 + [1] * 84
    matched = pool_order(range(len(signatures)), SEEDS[0], signatures)
    checked(sorted(i for b in matched for i in b) == list(range(len(signatures)))
            and all(len({signatures[i] for i in b}) == 2 for b in matched), "Matched portable order is degenerate")
    ids = ["b", "a"]
    ims = [{"image_id": v, "caption_ids": [f"{v}{i}" for i in range(5)]} for v in ids]
    queries = [{"image_id": r["image_id"], "caption_id": c} for r in ims for c in r["caption_ids"]]
    scores = np.zeros((10, 2), dtype=np.float32)
    scores[4, 0], scores[8, 1], scores[0, 1] = 1.0, 0.8, 0.9
    out = retrieval_ranks(scores, ims, queries)
    checked([r["rank"] for r in out["I2T"]] == [1, 2] and out["I2T"][0]["top10"][0] == "b4"
            and out["T2I"][1]["rank"] == 2 and out["T2I"][7]["rank"] == 1, "Multi-positive or tie sorting regression")

    class VisionHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 5)

        def forward(self, x, mask):
            return self.proj((x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))

    torch.manual_seed(SEEDS[0])
    model = torch.nn.Module()
    model.vision_model = torch.nn.Module()
    model.vision_model.head = VisionHead()
    model.longtext_head = torch.nn.Linear(8, 5)
    model.logit_scale = torch.nn.Parameter(torch.tensor(1.0))
    pack = {"hidden": torch.randn(14, 3, 8), "mask": torch.ones(14, 3, dtype=torch.bool), "text_pool": torch.randn(8, 8)}
    aux = (list(range(6)), list(range(8, 14)), torch.randn(6, 8), torch.tensor([0, 0, 1, 2, 3, 3]), torch.ones(6))
    initial = {k: p.detach().clone() for k, p in model.state_dict().items()}
    params = list(model.parameters())
    heads = [p for k, p in model.named_parameters() if k != "logit_scale"]
    first = {}
    for a in ARMS:
        model.load_state_dict(initial)
        opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01)
        q = train_step(torch, model, pack, list(range(8)), list(range(8)), aux, a, opt,
                       torch.amp.GradScaler("cuda", enabled=False), heads, params)
        checked(q["aux_visits"] == (0 if a == "supervised" else 6), "Wrong auxiliary count")
        if a != "supervised":
            checked(math.isclose(q["aux_ratio_preclip"], AUX_RATIO, abs_tol=1e-10), "Wrong gradient dose")
        first[a] = q["supervised_loss"]
    checked(len(set(first.values())) == 1, "Arms do not start with identical supervised loss")
    print("CPU smoke passed: 4 train objectives, matching gradient budget, five positives, exact-score ties")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preflight", "smoke", "cache", "train", "evaluate"))
    ap.add_argument("--prepared", type=Path, default=DATA)
    ap.add_argument("--cache", type=Path, default=HERE / "external_rsitmd" / "prefix_cache")
    ap.add_argument("--run", type=Path, default=HERE / "external_rsitmd" / "fit_01")
    ap.add_argument("--split", choices=("train", "validation", "test"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--image-batch", type=int, default=16)
    ap.add_argument("--skip-portable", action="store_true", help="Cache training prefixes without building portable captions")
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    a.prepared, a.cache, a.run = (p.resolve() for p in (a.prepared, a.cache, a.run))
    if a.mode == "preflight":
        preflight(a.prepared)
    elif a.mode == "smoke":
        smoke(a.prepared)
    elif a.mode == "cache":
        split = a.split or "train"
        if split == "test":
            ap.error("Test prefixes are only opened inside a verified test evaluation")
        if split == "train":
            train_guard(a.prepared)
        cache_prefix(a.prepared, a.cache, split, base_model(), a.image_batch, build_portable=not a.skip_portable)
    elif a.mode == "train":
        train(a.prepared, a.cache, a.run, a.arms)
    else:
        split = a.split or "validation"
        if split not in ("validation", "test"):
            ap.error("Evaluation split must be validation or test")
        evaluate(a.prepared, a.cache, a.run, split, a.unlock_test, a.image_batch)


if __name__ == "__main__":
    main()
