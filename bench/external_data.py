"""Read isolated RSITMD manifests and encode FG-CLIP 2 frozen prefixes.

Training and evaluation are separate calls. The portable pseudo-caption
builder uses only retrieved L text and frozen RGB embeddings; it does not
read the source archive, the audit index, or the evaluation directory.
"""

from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re


ID = re.compile(r"rs_[a-f0-9]{20}")
CAPTION_ID = re.compile(r"cap_[a-f0-9]{20}")
IMAGE_ONLY = {"image_id", "image_path"}
L_KEYS = IMAGE_ONLY | {"caption_id", "text"}
QUERY_KEYS = {"image_id", "caption_id", "text"}
IMAGE_KEYS = IMAGE_ONLY | {"caption_ids"}


def _unique(values, context):
    values = list(values)
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {context}")
    return values


def _read(path, keys, hashes):
    raw = path.read_bytes()
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows or any(type(r) is not dict or set(r) != keys for r in rows):
        raise ValueError(f"invalid schema in {path.name}")
    for r in rows:
        if not isinstance(r["image_id"], str) or not ID.fullmatch(r["image_id"]):
            raise ValueError(f"invalid pseudonymous image id in {path.name}")
        if "caption_id" in keys and (
            not isinstance(r["caption_id"], str) or not CAPTION_ID.fullmatch(r["caption_id"])
            or not isinstance(r["text"], str) or not r["text"].strip()
        ):
            raise ValueError(f"invalid caption in {path.name}")
    return rows


def _image_paths(base, rows, directory):
    image_root = (base / directory / "images").resolve(strict=True)
    if image_root.parent != base / directory or image_root.name != "images":
        raise ValueError("image directory escapes scoped partition")
    paths = []
    for row in rows:
        expected = f"{directory}/images/{row['image_id']}.png"
        if row["image_path"] != expected:
            raise ValueError("unexpected image path in scoped manifest")
        path = (base / expected).resolve(strict=True)
        if path.parent != image_root or not path.is_file():
            raise ValueError("image path escapes scoped directory")
        paths.append(path)
    return paths


def load_external_manifests(prepared, *, split="train", limit=None):
    """Validate paths, caption scope and partitions before any model call.

    `limit` is only for a smoke check (per L/U partition or evaluation image
    count). Validation and test preserve all published queries for each image.
    """
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unknown split {split!r}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    root = Path(prepared).resolve(strict=True)
    directory = "model_input" if split == "train" else "evaluation"
    folder = (root / directory).resolve(strict=True)
    if folder.parent != root or folder.name != directory:
        raise ValueError("manifest directory escapes prepared dataset")
    hashes = {}

    def read(name, keys):
        path = (folder / name).resolve(strict=True)
        if path.parent != folder or path.name != name:
            raise ValueError("manifest path escapes prepared dataset")
        return _read(path, keys, hashes)

    if split == "train":
        l = read("train_L.jsonl", L_KEYS)
        u = read("train_U.jsonl", IMAGE_ONLY)
        images = read("train_images.jsonl", IMAGE_ONLY)
        li = set(_unique((r["image_id"] for r in l), "labeled image"))
        ui = set(_unique((r["image_id"] for r in u), "unlabeled image"))
        _unique((r["caption_id"] for r in l), "labeled caption")
        paths = {r["image_id"]: r["image_path"] for r in images}
        if (len(paths) != len(images) or li & ui or li | ui != set(paths)
            or any(r["image_path"] != paths[r["image_id"]] for r in l + u)):
            raise ValueError("L/U are not a strict partition of the image-only training manifest")
        l, u = l[:limit], u[:limit]
        keep = {r["image_id"] for r in l + u}
        images = [r for r in images if r["image_id"] in keep]
        texts = l
        out = {"l": l, "u": u}
    else:
        images = read(f"{split}_images.jsonl", IMAGE_KEYS)
        queries = read(f"{split}_queries.jsonl", QUERY_KEYS)
        ids = set(_unique((r["image_id"] for r in images), "gallery image"))
        qids = set(_unique((r["caption_id"] for r in queries), "query"))
        by_image = defaultdict(set)
        for q in queries:
            by_image[q["image_id"]].add(q["caption_id"])
        declared = []
        for r in images:
            cids = r["caption_ids"]
            if not isinstance(cids, list) or len(cids) != 5 or set(cids) != by_image[r["image_id"]]:
                raise ValueError("eval manifest must link five valid caption IDs to each image")
            declared.extend(cids)
        if set(by_image) != ids or len(declared) != len(qids) or set(declared) != qids:
            raise ValueError("eval queries do not exactly correspond to the declared positives")
        images = images[:limit]
        keep = {r["image_id"] for r in images}
        texts = [r for r in queries if r["image_id"] in keep]
        out = {"query_rows": texts}
    image_ids = [r["image_id"] for r in images]
    return dict(out, split=split, smoke_limit=limit, image_rows=images,
                image_paths=_image_paths(root, images, directory), text_rows=texts,
                image_ids=image_ids, image_index={name: i for i, name in enumerate(image_ids)},
                manifest_sha256=hashes)


def _to(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def _amp(torch, device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _put(torch, dest, value, start, total, dtype=None):
    value = value.detach().to(device="cpu", dtype=dtype)
    if dest is None:
        dest = torch.empty((total, *value.shape[1:]), dtype=value.dtype, device="cpu")
    dest[start:start + len(value)] = value
    return dest


def encode_text_prefix(texts, model, tokenizer, torch, *, batch_size=32,
                       max_length=196, half_storage=False, amp=False):
    """Return (CPU text prefixes, untruncated token lengths, P0 unit vectors)."""
    if not texts or batch_size < 1:
        raise ValueError("need nonempty texts and a positive batch size")
    if model.training:
        raise ValueError("prefix extraction requires model.eval() and the frozen starting state")
    device = next(model.parameters()).device
    pools, vectors, lengths = None, None, []
    dtype = torch.float16 if half_storage else torch.float32
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = [s.lower() for s in texts[i:i + batch_size]]
            lengths.extend(len(x) for x in tokenizer(chunk, truncation=False)["input_ids"])
            b = _to(tokenizer(chunk, padding="max_length", max_length=max_length,
                              truncation=True, return_tensors="pt"), device)
            with _amp(torch, device, amp):
                pool = model.text_model(input_ids=b["input_ids"], attention_mask=b.get("attention_mask"),
                                        walk_type="long").pooler_output
                vector = model.longtext_head(pool)
            pools = _put(torch, pools, pool, i, len(texts), dtype)
            vector = torch.nn.functional.normalize(vector.float(), dim=-1)
            vectors = _put(torch, vectors, vector, i, len(texts), torch.float32)
    if not bool(torch.isfinite(pools).all()) or not bool(torch.isfinite(vectors).all()):
        raise ValueError("nonfinite text prefixes")
    return pools, lengths, vectors


def _encode_image_prefix(paths, model, processor, torch, *, batch_size, max_patches,
                         half_storage, amp):
    from PIL import Image

    if not paths or batch_size < 1:
        raise ValueError("need nonempty images and a positive batch size")
    device = next(model.parameters()).device
    dtype = torch.float16 if half_storage else torch.float32
    hidden, masks, vectors = None, None, None
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            rgb = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as image:
                    rgb.append(image.convert("RGB"))
            try:
                batch = _to(processor(images=rgb, max_num_patches=max_patches, return_tensors="pt"), device)
            finally:
                for image in rgb:
                    image.close()
            mask = batch["pixel_attention_mask"]
            with _amp(torch, device, amp):
                out = model.vision_model(pixel_values=batch["pixel_values"], attention_mask=mask,
                                         spatial_shapes=batch["spatial_shapes"])
            if not bool(torch.isfinite(out.last_hidden_state).all()):
                raise ValueError("nonfinite image prefixes")
            hidden = _put(torch, hidden, out.last_hidden_state, i, len(paths), dtype)
            masks = _put(torch, masks, mask, i, len(paths))
            vector = torch.nn.functional.normalize(out.pooler_output.float(), dim=-1)
            vectors = _put(torch, vectors, vector, i, len(paths), torch.float32)
            done = i + len(mask)
            if done == len(paths) or (i // batch_size + 1) % 32 == 0:
                print(f"Image prefixes: {done}/{len(paths)}", flush=True)
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("nonfinite image vectors")
    return hidden, masks, vectors


def prepare_external(prepared, model, processor, tokenizer, torch, *, split="train",
                     image_batch_size=16, text_batch_size=32, limit=None):
    """Encode on the caller's model device; store train FP16 and eval FP32 on CPU.

    Use the untouched P0 model: returned image/text vectors reflect the current
    projection heads, while trainable head input tensors remain detached.
    `hidden`, `mask` and `p0_images` index by `image_ids`; `text_pool`,
    `text_lengths` and `p0_texts` index by `text_rows` (L or eval queries).
    """
    if model.training:
        raise ValueError("prefix extraction requires model.eval() and untouched starting heads")
    data = load_external_manifests(prepared, split=split, limit=limit)
    is_train = split == "train"
    data["hidden"], data["mask"], data["p0_images"] = _encode_image_prefix(
        data["image_paths"], model, processor, torch, batch_size=image_batch_size,
        max_patches=256, half_storage=is_train, amp=is_train)
    data["text_pool"], data["text_lengths"], data["p0_texts"] = encode_text_prefix(
        [r["text"] for r in data["text_rows"]], model, tokenizer, torch,
        batch_size=text_batch_size, half_storage=is_train, amp=is_train)
    return data


# Delimiters remove quantities, directions and sentence scaffolding; a phrase
# transfers only a recurring literal L span, with no interpolation or synonyms.
_CUT = frozenset((
    "a an and are as at be been beside both by can consists could each for from has have in into is it its "
    "lies lie looks many may more near next of on one only or other over said see several shows some "
    "stands stand than that the their them then there these they this those through to toward under was "
    "were which while will with within without you across along contains containing depicts includes "
    "located surrounded appears appeared appear seen visible different another numerous few most all "
    "above below close far left right top bottom front center middle behind first second two three four "
    "five six seven eight nine ten next photograph picture photo image shot been being set clear clearly "
    "very large small bigger smaller larger relatively not no none never little"
).split())
_NEGATION = re.compile(r"\b(?:no|not|never|none|without|cannot)\b|n['’]t\b")


def _spans(text):
    spans = set()
    for clause in re.split(r"[.!?;,:()\[\]\n]", text.lower()):
        if _NEGATION.search(clause):
            continue
        run = []
        for word in re.findall(r"[a-z]+(?:-[a-z]+)?|[0-9]+", clause) + ["a"]:
            if word in _CUT or word.isdigit():
                if run:
                    # Both the whole phrase and head-ending suffixes can recur.
                    for count in range(2, min(4, len(run)) + 1):
                        spans.add(" ".join(run[-count:]))
                    run = []
            else:
                run.append(word)
    return sorted(spans)


def build_portable_captions(data, model, tokenizer, torch, *, top_k=16,
                            min_donors=2, min_near=0.55, near_slack=0.12,
                            text_slack=0.025, text_min=0.10, text_batch_size=32):
    """Try a shared L phrase backed by RGB neighbors and P0 text similarity.

    P0 visual similarity identifies a short list of distinct L images. A span
    must appear verbatim in at least `min_donors` L captions in that list. The
    U-to-span similarity must additionally clear an absolute floor and lie
    within `text_slack` of the average donor-to-span similarity. The emitted
    pseudo-caption keeps just the best supported phrase and abstains otherwise.
    Scores are model evidence, not human verified attributes or localization.
    """
    if data.get("split") != "train" or "query_rows" in data:
        raise ValueError("portable captioning only accepts the train partition")
    if (type(top_k) is not int or type(min_donors) is not int or top_k < min_donors or min_donors < 2
        or any(not math.isfinite(t) for t in (min_near, near_slack, text_slack, text_min))
        or not -1 <= min_near <= 1 or not -1 <= text_min <= 1 or near_slack < 0 or text_slack < 0):
        raise ValueError("invalid portable-caption thresholds")
    l, u = data["l"], data["u"]
    if any(set(r) != L_KEYS for r in l) or any(set(r) != IMAGE_ONLY for r in u):
        raise ValueError("unsafe scope for portable captioning")
    image_index, p0 = data["image_index"], data["p0_images"]
    li = [image_index[r["image_id"]] for r in l]
    ui = [image_index[r["image_id"]] for r in u]
    if set(li) & set(ui) or len(li) != len(set(li)) or len(ui) != len(set(ui)):
        raise ValueError("portable captioning requires distinct L and U images")
    donor = defaultdict(dict)
    for row_index, row in enumerate(l):
        for phrase in _spans(row["text"]):
            donor[phrase][row_index] = (row["image_id"], row["caption_id"])
    shared = sorted(p for p, support in donor.items() if len(support) >= min_donors)
    cfg = dict(top_k=top_k, min_donors=min_donors, min_near=min_near, near_slack=near_slack,
               text_slack=text_slack, text_min=text_min)
    if not shared:
        return [], {"algorithm": "rgb_retrieval_shared_l_phrase", "configuration": cfg,
                    "candidate_u": len(u), "paired_u": 0, "shared_l_phrases": 0,
                    "coverage": 0.0, "distinct_captions": 0,
                    "abstentions": {"no_shared_phrase": len(u)}}
    _, _, text_features = encode_text_prefix(
        shared, model, tokenizer, torch, batch_size=text_batch_size, half_storage=False, amp=False)
    phrase_index = {phrase: j for j, phrase in enumerate(shared)}
    phrase_by_l = defaultdict(list)
    for phrase in shared:
        for idx in donor[phrase]:
            phrase_by_l[idx].append(phrase)
    l_img = p0[li].float()
    u_img = p0[ui].float()
    sim = u_img @ l_img.T
    donor_text = l_img @ text_features.T
    u_text = u_img @ text_features.T
    neighbors = torch.argsort(sim, dim=1, descending=True, stable=True)[:, :min(top_k, len(l))].tolist()
    result, reasons = [], Counter()
    for i, row in enumerate(u):
        if float(sim[i, neighbors[i][0]]) < min_near:
            reasons["below_visual_neighbor_floor"] += 1
            continue
        cutoff = max(min_near, float(sim[i, neighbors[i][0]]) - near_slack)
        eligible = [j for j in neighbors[i] if float(sim[i, j]) >= cutoff]
        if len(eligible) < min_donors:
            reasons["not_enough_visual_neighbors"] += 1
            continue
        proposed = defaultdict(list)
        for idx in eligible:
            for phrase in phrase_by_l[idx]:
                proposed[phrase].append(idx)
        candidates = []
        for phrase, donors in proposed.items():
            if len(donors) < min_donors:
                continue
            col = phrase_index[phrase]
            target_score = float(u_text[i, col])
            anchor_score = float(donor_text[donors, col].mean())
            if target_score >= max(text_min, anchor_score - text_slack):
                candidates.append((phrase, donors, target_score, anchor_score))
        if not candidates:
            reasons["shared_phrase_without_text_embedding_support" if any(
                len(x) >= min_donors for x in proposed.values()) else "no_shared_phrase"] += 1
            continue
        phrase, donors, target_score, anchor_score = min(
            candidates, key=lambda c: (-c[2], -len(c[1]), -len(c[0].split()), c[0]))
        caption = phrase[0].upper() + phrase[1:] + "."
        result.append({"image_id": row["image_id"], "image": row["image_path"],
                       "proxy_group": row["image_id"], "caption": caption, "weight": 1.0,
                       "method": "rgb_retrieval_shared_l_phrase", "accepted_status": "model_supported_pseudo",
                       "evidence": {"phrase": phrase, "u_to_phrase_cosine": target_score,
                                    "mean_donor_to_phrase_cosine": anchor_score,
                                    "donors": [{"image_id": donor[phrase][j][0],
                                                "caption_id": donor[phrase][j][1],
                                                "u_to_donor_cosine": float(sim[i, j])} for j in donors]}})
    return result, {"algorithm": "rgb_retrieval_shared_l_phrase", "configuration": cfg,
                    "candidate_u": len(u), "paired_u": len(result), "shared_l_phrases": len(shared),
                    "coverage": len(result) / len(u), "distinct_captions": len({r['caption'] for r in result}),
                    "abstentions": dict(reasons)}
