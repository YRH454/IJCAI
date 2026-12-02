"""Matched FG-CLIP 2 public retrieval runs with an isolated text budget."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import statistics
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fit_external as ext
from external_data import _spans, encode_text_prefix, load_external_manifests
from assemble import RULES, assemble, choose
from aux_schedule import SPARSE, sparse_order


DATASETS = ("rsitmd", "rsicd", "flickr30k")
ARMS = ("supervised", "hard_pl", "soft_pl", "caption_ot", "global_hard_pl", "ours_assembled")
CHECK = ext.checked


def paths(name):
    runs = Path(os.environ.get("RETRIEVAL_BENCH_DIR", HERE)).resolve()
    work = runs / name
    if name == "rsitmd":
        old = runs.parent / "external_rsitmd"
        return old / "prepared", old / "prefix_cache", work / "pair_cache", work / "fit_01"
    return work / "prepared", work / "prefix_cache", work / "pair_cache", work / "fit_01"


def guard(prepared):
    ext.train_guard(prepared)
    source = (prepared.parent / "source").resolve()

    def deny(event, args):
        if event == "open" and args and isinstance(args[0], (str, Path)):
            p = Path(args[0]).absolute()
            if p.is_relative_to(source):
                raise PermissionError("Raw public image/annotation source is outside the training scope")

    sys.addaudithook(deny)


def preflight(prepared):
    m = load_external_manifests(prepared, split="train")
    nl, nu = len(m["l"]), len(m["u"])
    CHECK(abs(nl - .1 * (nl + nu)) <= 1, "Expected approximately 10% visible training pairs")
    for seed in ext.SEEDS:
        batches = ext.labeled_order(nl, seed)
        CHECK(min(map(len, batches)) > 1 and set(i for b in batches for i in b) == set(range(nl)),
              "Training budget missed L or produced a singleton L batch")
    print(f"Preflight: {nl:,} L, {nu:,} image-only U", flush=True)
    return m


def validate_pairs(pairs, m):
    l = {r["image_id"]: (r["caption_id"], set(_spans(r["text"]))) for r in m["l"]}
    u = {r["image_id"]: r["image_path"] for r in m["u"]}
    CHECK(len({r["image_id"] for r in pairs}) == len(pairs), "Repeated pseudo-pair image")
    for r in pairs:
        CHECK(r["image_id"] in u and r["image"] == u[r["image_id"]] and r["weight"] == 1., "Pair outside U")
        facts = r["facts"]
        CHECK(1 <= len(facts) <= RULES["max_facts"] and
              r["caption"] == "; ".join(f["phrase"] for f in facts).capitalize() + ".", "Untraced pseudo-caption")
        donor_sets = []
        for f in facts:
            ds = {d["image_id"] for d in f["donors"]}
            CHECK(len(ds) == len(f["donors"]) and len(ds) >= RULES["min_donors"], "Not enough distinct donors")
            CHECK(all(l[d["image_id"]][0] == d["caption_id"] and f["phrase"] in l[d["image_id"]][1]
                      for d in f["donors"]), "Fact was not copied from a visible L caption")
            donor_sets.append(ds)
        CHECK(len(donor_sets) < 2 or set.intersection(*donor_sets), "Missing joint donor support")


def load_or_assemble(pair_cache, m, pack, prefix, model, tokenizer, torch):
    pair_cache.mkdir(parents=True, exist_ok=True)
    p, a = pair_cache / "assembly_pairs.jsonl", pair_cache / "assembly_audit.json"
    identity = dict(builder_sha256=ext.sha(HERE / "assemble.py"), input_hashes=m["manifest_sha256"],
                    train_prefix_sha256=prefix["sha256"], starting_model_sha256=prefix["initial_model_state_sha256"])
    if a.is_file():
        audit, pairs = ext.read(a), ext.rows(p)
        CHECK(all(audit[k] == v for k, v in identity.items()) and audit["pairs_sha256"] == ext.sha(p)
              and audit["paired_u"] == len(pairs), "Previously assembled pairs differ from frozen inputs")
    else:
        pairs, audit = assemble(m, pack["p0_images"], model, tokenizer, torch)
        validate_pairs(pairs, m)
        ext.dump(p, pairs, lines=True)
        audit.update(identity, pairs_sha256=ext.sha(p))
        ext.dump(a, audit)
    validate_pairs(pairs, m)
    print(f"Assembled {len(pairs):,}/{len(m['u']):,} U; {audit['fact_count_histogram']} supported spans per pair", flush=True)
    return sorted(pairs, key=lambda r: r["image_id"]), audit, ext.sha(a)


def nearest_l(torch, image_features, l_image, u_image):
    bank = image_features[l_image].float()
    return torch.cat([(image_features[u_image[j:j + 512]].float() @ bank.T).argmax(1)
                      for j in range(0, len(u_image), 512)])


def global_step(torch, model, pack, l, li, u, ui, donor, l_signatures, opt, scaler, heads, params):
    opt.zero_grad(set_to_none=True)
    scale_before = scaler.get_scale()
    temperature = model.logit_scale.float().exp()
    i = ext.project_image(torch, model, pack, li, amp=True)
    bank = ext.project_text(torch, model, pack["text_pool"], slice(None), amp=True)
    l_loss = ext.symmetric_loss(torch, i, bank[l], temperature)
    x = ext.project_image(torch, model, pack, ui, amp=True)
    with torch.autocast(x.device.type, enabled=False):
        cosine = (x.float() @ bank.float().T) * temperature.detach()
        equivalent = l_signatures[donor[u]].to(x.device)[:, None] == l_signatures.to(x.device)[None, :]
        raw = (cosine.logsumexp(1) - cosine.masked_fill(~equivalent, -torch.inf).logsumexp(1)).mean()
    g = [q.detach().float() / scale_before
         for q in torch.autograd.grad(raw * scale_before, heads, retain_graph=True)]
    scaler.scale(l_loss).backward()
    scaler.unscale_(opt)
    sn, an = ext.grad_norm(torch, [p.grad for p in heads]), ext.grad_norm(torch, g)
    CHECK(sn > 0 and an > 0 and math.isfinite(sn) and math.isfinite(an), "Invalid global PL norm")
    gain = ext.AUX_RATIO * sn / an
    for p, q in zip(heads, g):
        p.grad.add_(q, alpha=gain)
    preclip = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    scaler.step(opt)
    scaler.update()
    CHECK(scaler.get_scale() >= scale_before, "AMP unexpectedly skipped an update")
    return dict(supervised_loss=float(l_loss.detach()), aux_loss=float(raw.detach()),
                aux_ratio_preclip=gain * an / sn, aux_visits=len(u), preclip=preclip)


def train(prepared, cache, pair_cache, run, image_batch, *, sparse=False):
    guard(prepared)
    m = preflight(prepared)
    base = ext.base_model()
    torch, runtime, model, _, tokenizer, names, frozen, start = base
    ext.N_L, ext.N_U = len(m["l"]), len(m["u"])
    if not ext.pack_path(cache, "train").is_file():
        ext.cache_prefix(prepared, cache, "train", base, image_batch, build_portable=False)
    pack, prefix = ext.load_prefix(cache, m, base)
    pairs, audit, audit_sha = load_or_assemble(pair_cache, m, pack, prefix, model, tokenizer, torch)
    CHECK(bool(pairs) and (sparse or len(pairs) >= 2 * ext.STEPS),
          "Not enough supported U pairs to use every step")
    captions = [r["caption"] for r in pairs]
    unique = sorted(set(captions))
    codes = {c: j for j, c in enumerate(unique)}
    v, lengths, _ = encode_text_prefix(unique, model, tokenizer, torch, half_storage=True, amp=True)
    CHECK(max(lengths) <= 196, "A generated caption exceeds the fixed text limit")
    pseudo_pool = v[[codes[c] for c in captions]]
    groups = {s: j for j, s in enumerate(sorted({ext.canonical(c) for c in captions}))}
    sig = torch.tensor([groups[ext.canonical(c)] for c in captions])
    weights = torch.ones(len(pairs))
    labeled_sig = torch.tensor([ext.canonical(r["text"]) == "" for r in m["l"]])
    lc = [ext.canonical(r["text"]) for r in m["l"]]
    CHECK(not bool(labeled_sig.any()), "Empty normalized L text")
    lid = {x: j for j, x in enumerate(sorted(set(lc)))}
    labeled_sig = torch.tensor([lid[x] for x in lc])
    l_img = [m["image_index"][r["image_id"]] for r in m["l"]]
    u_img = [m["image_index"][r["image_id"]] for r in pairs]
    global_donors = nearest_l(torch, pack["p0_images"], l_img, u_img)
    l_order = {str(s): ext.labeled_order(len(l_img), s) for s in ext.SEEDS}
    signatures = sig.tolist()
    u_order = {str(s): (sparse_order(signatures, s, ext.STEPS) if sparse else
                        ext.pool_order(range(len(u_img)), s, signatures)) for s in ext.SEEDS}
    for s, u in u_order.items():
        CHECK(sorted(i for b in u for i in b) == list(range(len(u_img))) and
              all(len({signatures[i] for i in b}) > 1 for b in u if b or not sparse),
              f"Degenerate auxiliary schedule for {s}")
    active = {s: [j for j, b in enumerate(order) if b] for s, order in u_order.items()}
    plan = dict(status="frozen_before_training", seeds=list(ext.SEEDS), arms=list(ARMS), steps=ext.STEPS,
                l_batch=ext.L_BATCH, l_exposures=sum(map(len, next(iter(l_order.values())))), l_order=l_order,
                candidate_u=len(m["u"]), matched_u_per_aux_arm=len(pairs),
                matched_u_policy="same assembled supported U images for every auxiliary arm", u_order=u_order,
                labeled_ids=[r["image_id"] for r in m["l"]], unlabeled_ids=[r["image_id"] for r in pairs],
                aux_preclip_gradient_ratio=ext.AUX_RATIO, optimizer="AdamW", lr=1e-5, weight_decay=.01, clip_grad=1.0,
                aux_target="within-step L image similarity Hard/Soft/OT; global frozen top-1 over all L; merged assembled captions",
                caption_ot_iterations=10, pseudo_caption_recipe=audit["configuration"],
                initial_model_state_sha256=start, frozen_backbone_sha256=frozen, trainable_names=names,
                train_prefix_sha256=prefix["sha256"], train_manifests=m["manifest_sha256"],
                assembly_audit_sha256=audit_sha, assembly_pairs_sha256=audit["pairs_sha256"],
                global_l_donor_indices=global_donors.tolist(),
                fit_code_sha256=ext.sha(Path(__file__)), external_runner_sha256=ext.sha(Path(ext.__file__)),
                external_data_sha256=ext.sha(HERE.parent / "external_data.py"),
                baseline_targets_sha256=ext.sha(HERE.parent / "baseline_targets.py"), test_used=False, hidden_u_text_used=False)
    if sparse:
        active_steps = next(iter(active.values()))
        CHECK(all(js == active_steps for js in active.values()), "Unequal sparse step placement")
        plan.update(aux_schedule=SPARSE, sparse_auxiliary_steps=active_steps,
                    aux_schedule_code_sha256=ext.sha(HERE / "aux_schedule.py"))
    run.mkdir(parents=True, exist_ok=True)
    p = run / "plan.json"
    if p.exists():
        CHECK(ext.read(p) == plan, "Resume refused: frozen plan differs")
    else:
        ext.dump(p, plan)
    ph = ext.sha(p)
    receipt = dict(status="running", plan_sha256=ph, seeds=list(ext.SEEDS), arms={str(s): {} for s in ext.SEEDS})
    initial = {n: model.state_dict()[n].detach().cpu().clone() for n in names}
    params = [p for p in model.parameters() if p.requires_grad]
    heads = [p for n, p in model.named_parameters() if p.requires_grad and n != "logit_scale"]
    model.vision_model.head.train()
    model.longtext_head.train()
    for seed in ext.SEEDS:
        s = str(seed)
        for arm in ARMS:
            d = run / f"seed_{s}" / arm
            ckpt = d / "trainable.pt"
            if (d / "summary.json").is_file():
                summary = ext.read(d / "summary.json")
                CHECK(summary["plan_sha256"] == ph and summary["status"] == "complete" and
                      summary["weight_sha256"] == ext.sha(ckpt), "Bad completed checkpoint")
            else:
                d.mkdir(parents=True, exist_ok=True)
                model.load_state_dict(initial, strict=False)
                runtime.seed_all(seed)
                opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01)
                scaler = torch.amp.GradScaler("cuda", init_scale=128.)
                logs, seen, t0 = [], 0, time.perf_counter()
                for j, l in enumerate(l_order[s]):
                    u = u_order[s][j] if arm != "supervised" else []
                    li, ui = [l_img[i] for i in l], [u_img[i] for i in u]
                    if not u:
                        metric = ext.train_step(torch, model, pack, l, li, None, "supervised", opt, scaler, heads, params)
                    elif arm == "global_hard_pl":
                        metric = global_step(torch, model, pack, l, li, u, ui, global_donors, labeled_sig,
                                             opt, scaler, heads, params)
                    else:
                        name = "ours_portable" if arm == "ours_assembled" else arm
                        aux = (u, ui, pseudo_pool, sig, weights)
                        metric = ext.train_step(torch, model, pack, l, li, aux, name, opt, scaler, heads, params)
                    seen += len(l)
                    logs.append(dict(step=j + 1, l_exposures=seen, **metric))
                    if j == 0 or (j + 1) % 28 == 0:
                        print(f"{s} {arm} {j + 1}/{ext.STEPS}: {time.perf_counter() - t0:.1f}s", flush=True)
                u_visits = sum(r["aux_visits"] for r in logs)
                ratios = [r["aux_ratio_preclip"] for r in logs if r["aux_visits"]]
                CHECK(seen == plan["l_exposures"] and u_visits == (0 if arm == "supervised" else len(pairs)),
                      "Exposure differs from frozen protocol")
                CHECK([j for j, r in enumerate(logs) if r["aux_visits"]] == ([] if arm == "supervised" else active[s]),
                      "Actual U updates differ from the frozen schedule")
                CHECK(runtime.state_digest({n: t for n, t in model.state_dict().items() if n not in names}) == frozen,
                      "Frozen encoder tensors changed")
                tensors = {n: model.state_dict()[n].detach().cpu().clone() for n in names}
                ext.save(torch, ckpt, dict(tensors=tensors, seed=seed, arm=arm, plan_sha256=ph))
                ext.dump(d / "steps.jsonl", logs, lines=True)
                summary = dict(status="complete", seed=seed, arm=arm, plan_sha256=ph, weight_sha256=ext.sha(ckpt),
                               steps=ext.STEPS, l_exposures=seen, u_visits=u_visits,
                               median_aux_ratio=statistics.median(ratios) if ratios else None,
                               elapsed_seconds=round(time.perf_counter() - t0, 2))
                if sparse:
                    summary["active_auxiliary_steps"] = len(ratios)
                ext.dump(d / "summary.json", summary)
            receipt["arms"][s][arm] = summary
            ext.dump(run / "run_manifest.json", receipt)
    receipt["status"] = "complete"
    ext.dump(run / "run_manifest.json", receipt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("mode", choices=("preflight", "train", "validation", "test"))
    ap.add_argument("--image-batch", type=int, default=32)
    ap.add_argument("--sparse-auxiliary", action="store_true", help="Use the fixed, low-coverage Flickr30K diagnostic.")
    args = ap.parse_args()
    if args.sparse_auxiliary and (args.dataset, args.mode) != ("flickr30k", "train"):
        ap.error("--sparse-auxiliary is only for Flickr30K training")
    prepared, cache, pair_cache, run = paths(args.dataset)
    if args.mode == "preflight":
        guard(prepared)
        preflight(prepared)
    elif args.mode == "train":
        train(prepared, cache, pair_cache, run, args.image_batch, sparse=args.sparse_auxiliary)
    else:
        ext.evaluate(prepared, cache, run, args.mode, args.mode == "test", args.image_batch)
