"""Construct short pseudo-captions from visible L spans and frozen features only."""
from collections import Counter, defaultdict

from external_data import _spans, encode_text_prefix


RULES = dict(top_k=16, min_donors=2, min_near=.55, near_slack=.12,
             text_slack=.025, text_min=.10, max_facts=2, min_joint_donors=1)


def normalized_words(phrase):
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in phrase.replace("-", " ").split()}


def choose(candidates):
    """Keep one supported phrase and, if co-supported, one distinct second phrase."""
    ordered = sorted(candidates, key=lambda c: (-c[2], -len(c[1]), -len(c[0].split()), c[0]))
    first = ordered[0]
    chosen = [first]
    overlap = normalized_words(first[0])
    for other in ordered[1:]:
        if overlap & normalized_words(other[0]):
            continue
        if len(set(first[1]) & set(other[1])) >= RULES["min_joint_donors"]:
            chosen.append(other)
            break
    return chosen[:RULES["max_facts"]]


def assemble(manifest, p0_images, model, tokenizer, torch):
    if manifest.get("split") != "train" or "query_rows" in manifest:
        raise ValueError("Evidence assembly only accepts isolated train manifests")
    labeled, unlabeled, image_index = (manifest[k] for k in ("l", "u", "image_index"))
    assert all(set(r) == {"image_id", "image_path"} for r in unlabeled)
    spans = defaultdict(list)
    for j, row in enumerate(labeled):
        for p in _spans(row["text"]):
            spans[p].append(j)
    phrases = sorted(p for p, ds in spans.items() if len(ds) >= RULES["min_donors"])
    if not phrases:
        raise ValueError("No recurrent phrases in visible labeled captions")
    _, _, pv = encode_text_prefix(phrases, model, tokenizer, torch, half_storage=False, amp=False)
    lv = p0_images[[image_index[r["image_id"]] for r in labeled]].float()
    uv = p0_images[[image_index[r["image_id"]] for r in unlabeled]].float()
    l_scores = lv @ pv.T
    by_l = defaultdict(list)
    for j, p in enumerate(phrases):
        for i in spans[p]:
            by_l[i].append(j)
    pairs, reasons = [], Counter()
    for start in range(0, len(uv), 512):
        chunk = uv[start:start + 512]
        sim, text_sim = chunk @ lv.T, chunk @ pv.T
        idx = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :RULES["top_k"]].tolist()
        for i, nearest in enumerate(idx):
            row = unlabeled[start + i]
            best = float(sim[i, nearest[0]])
            if best < RULES["min_near"]:
                reasons["below_visual_neighbor_floor"] += 1
                continue
            floor = max(RULES["min_near"], best - RULES["near_slack"])
            proposed = defaultdict(list)
            for j in nearest:
                if float(sim[i, j]) >= floor:
                    for p in by_l[j]:
                        proposed[p].append(j)
            eligible = [(p, ds) for p, ds in proposed.items() if len(ds) >= RULES["min_donors"]]
            candidates = []
            for p, ds in eligible:
                s, ref = float(text_sim[i, p]), float(l_scores[ds, p].mean())
                if s >= max(RULES["text_min"], ref - RULES["text_slack"]):
                    candidates.append((phrases[p], ds, s, ref))
            if not candidates:
                reasons["insufficient_text_support" if eligible else "no_recurrent_neighbor_phrase"] += 1
                continue
            selected = choose(candidates)
            facts = [{"phrase": p, "image_phrase_cosine": s, "donor_mean_cosine": ref,
                      "donors": [{"image_id": labeled[j]["image_id"], "caption_id": labeled[j]["caption_id"],
                                  "image_cosine": float(sim[i, j])} for j in ds]}
                     for p, ds, s, ref in selected]
            caption = "; ".join(p for p, _, _, _ in selected).capitalize() + "."
            pairs.append(dict(image_id=row["image_id"], image=row["image_path"], caption=caption, weight=1., facts=facts))
    audit = dict(algorithm="two_supported_spans_share_a_donor", configuration=RULES,
                 candidate_u=len(unlabeled), paired_u=len(pairs), coverage=len(pairs) / len(unlabeled),
                 distinct_captions=len({r["caption"] for r in pairs}),
                 fact_count_histogram=dict(sorted(Counter(len(r["facts"]) for r in pairs).items())),
                 rejected_u=sum(reasons.values()), abstentions=dict(reasons), shared_l_phrases=len(phrases),
                 hidden_u_text_used=False, validation_or_test_used=False)
    assert len(pairs) + sum(reasons.values()) == len(unlabeled)
    return pairs, audit
