"""Prepare the Stanford Karpathy Flickr30K split for image-only semi-supervision."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

from PIL import Image


HERE = Path(__file__).resolve().parent
VERSION = "flickr30k-karpathy-ijcai-20261202-v1"
HF_COMMIT = "2b239befc81b6e3f035ce6bd52f5f4d60f5625f7"
IMAGE_URL = f"https://huggingface.co/datasets/nlphuji/flickr30k/resolve/{HF_COMMIT}/flickr30k-images.zip"
CAPTION_URL = "https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip"
IMAGE_SHA = "2ce2420c0d17f0531deaa89ac657b4d5067ec519da16ff1ea12acbf5619c7391"
CAPTION_SHA = "4cfd70132527b80933105e5829dc9034eaab9573482e2e680abbab6130244817"
RAW_SPLITS = {"train": 29000, "val": 1014, "test": 1000}
N_TRAIN, N_L = 3440, 344
NEAR_DISTANCE = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(*parts):
    return hashlib.sha256("\0".join((VERSION, *map(str, parts))).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def normalized(text):
    return " ".join(text.casefold().split())


def caption(src):
    text = src["raw"]
    require(isinstance(text, str) and normalized(text), "Empty Stanford caption")
    return dict(caption_id="cap_" + digest("caption", src["sentid"])[:20], text=text.strip())


def difference_hash(rgb):
    gray = rgb.convert("L")
    xs = gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    ys = gray.resize((8, 9), Image.Resampling.LANCZOS).tobytes()
    bits = [xs[y * 9 + x] > xs[y * 9 + x + 1] for y in range(8) for x in range(8)]
    bits += [ys[y * 8 + x] > ys[(y + 1) * 8 + x] for y in range(8) for x in range(8)]
    result = 0
    for bit in bits:
        result = (result << 1) | bit
    return result


def make_decoder(image_zip, members, staging):
    def decode(src):
        source_split = src["split"]
        namespace = "model_input" if source_split == "train" else "evaluation"
        iid = "rs_" + digest("image", src["imgid"])[:20]
        path = f"{namespace}/images/{iid}.png"
        with Image.open(io.BytesIO(image_zip.read(members[src["filename"]]))) as orig:
            require(orig.format == "JPEG", f"Unexpected image format: {src['filename']}")
            decoded = orig.convert("RGB")
        pixels = decoded.tobytes()
        # A fresh RGB image has no source JPEG/EXIF fields.
        rgb = Image.frombytes("RGB", decoded.size, pixels)
        key = hashlib.sha256(f"RGB:{rgb.width}x{rgb.height}\0".encode() + pixels).hexdigest()
        rgb.save(staging / path, format="PNG", compress_level=1)
        return dict(image_id=iid, image_path=path, source=src, rgb_sha256=key,
                    size=f"{rgb.width}x{rgb.height}", dhash=difference_hash(rgb))
    return decode


def source_rows(archive):
    with zipfile.ZipFile(archive) as zs:
        source = json.loads(zs.read("dataset_flickr30k.json"))
    rows = source["images"]
    require(source["dataset"] == "flickr30k" and Counter(x["split"] for x in rows) == RAW_SPLITS,
            "Unexpected Stanford Flickr30K partition")
    require(len({x["imgid"] for x in rows}) == len({x["filename"] for x in rows}) == len(rows),
            "Duplicate source image ID or name")
    require(all(re.fullmatch(r"\d+\.jpg", x["filename"]) for x in rows), "Unexpected source member name")
    return rows


def image_members(archive, source):
    names = [n for n in archive.namelist() if re.fullmatch(r"\d+\.jpg", PurePosixPath(n).name)]
    members = {PurePosixPath(n).name: n for n in names}
    require(len(members) == len(names) == 31783 and {x["filename"] for x in source} <= set(members),
            "Flickr30K image mirror does not cover the Stanford split with unique names")
    return members


def collect_decoded(image_zip, members, source, staging, workers):
    decode = make_decoder(image_zip, members, staging)
    evaluation = [r for r in source if r["split"] != "train"]
    train_order = sorted((r for r in source if r["split"] == "train"), key=lambda r: digest("train-pool", r["imgid"]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        heldout = list(pool.map(decode, evaluation))
        print(f"Decoded all {len(heldout)} evaluation images", flush=True)
        heldout_rgb = {r["rgb_sha256"] for r in heldout}
        train_rgb = set()
        train, excluded = [], []
        offset = 0
        while offset < len(train_order) and len(train) < N_TRAIN:
            end = offset + min(128, N_TRAIN - len(train))
            for row in pool.map(decode, train_order[offset:end]):
                pixels = row["rgb_sha256"]
                if pixels in heldout_rgb or pixels in train_rgb:
                    excluded.append(dict(source_imgid=row["source"]["imgid"], rgb_sha256=pixels,
                                         reason="exact_eval_pixels" if pixels in heldout_rgb else "exact_train_pixels"))
                    (staging / row["image_path"]).unlink()
                else:
                    train.append(row)
                    train_rgb.add(pixels)
            offset = end
            if offset % 640 == 0 or len(train) == N_TRAIN:
                print(f"Decoded {len(train)}/{N_TRAIN} accepted training images", flush=True)
    require(len(train) == N_TRAIN, "Not enough unique training images")
    return train, heldout, excluded


def image_row(row):
    return {k: row[k] for k in ("image_id", "image_path")}


def find_near(rows):
    # Partition the 128-bit hash into 9 chunks. For a pair at distance <= 8,
    # at least one chunk is identical, so buckets introduce no false negatives.
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        for block in range(NEAR_DISTANCE + 1):
            buckets[block, (row["dhash"] >> (14 * block)) & (0xffff if block == NEAR_DISTANCE else 0x3fff)].append(i)
    flagged = set()
    for bucket in buckets.values():
        for k, i in enumerate(bucket):
            a = rows[i]
            for j in bucket[k + 1:]:
                b = rows[j]
                if a["split"] == b["split"] or a["rgb_sha256"] == b["rgb_sha256"] or (i, j) in flagged:
                    continue
                distance = bin(a["dhash"] ^ b["dhash"]).count("1")
                if distance <= NEAR_DISTANCE:
                    flagged.add((i, j))
    return [dict(image_id_a=rows[i]["image_id"], image_id_b=rows[j]["image_id"],
                 split_a=rows[i]["split"], split_b=rows[j]["split"],
                 dhash_128_distance=bin(rows[i]["dhash"] ^ rows[j]["dhash"]).count("1")) for i, j in sorted(flagged)]


def prepare(images, captions, out, workers):
    require(not out.exists() and workers > 0, "Output exists or invalid worker count")
    staging = out.with_name(out.name + ".preparing")
    staging.mkdir(parents=True)
    train_dir, eval_dir, audit_dir = (staging / name for name in ("model_input", "evaluation", "audit"))
    for folder in (train_dir / "images", eval_dir / "images", audit_dir):
        folder.mkdir(parents=True)
    print("Verifying the pinned source archives", flush=True)
    require(sha(images) == IMAGE_SHA and sha(captions) == CAPTION_SHA, "Pinned archive SHA-256 mismatch")
    source = source_rows(captions)
    with zipfile.ZipFile(images) as image_zip:
        members = image_members(image_zip, source)
        train, heldout, excluded = collect_decoded(image_zip, members, source, staging, workers)
    rows = sorted(train + heldout, key=lambda r: r["image_id"])
    require(len({r["image_id"] for r in rows}) == len(rows), "Pseudonymous image ID collision")
    labeled = {r["image_id"] for r in sorted(train, key=lambda r: digest("labeled", r["source"]["imgid"]))[:N_L]}
    for r in rows:
        partition = r["source"]["split"]
        r["split"] = {"val": "validation", "test": "test"}.get(
            partition, "train_L" if r["image_id"] in labeled else "train_U")
    expected = {"train_L": N_L, "train_U": N_TRAIN - N_L, "validation": RAW_SPLITS["val"], "test": RAW_SPLITS["test"]}
    require(Counter(r["split"] for r in rows) == expected, "Wrong prepared split counts")
    l, u = ([r for r in rows if r["split"] == s] for s in ("train_L", "train_U"))
    visible = []
    for r in l:
        texts = r["source"]["sentences"]
        require(len(texts) == 5, "Expected five captions before selection of one visible caption")
        chosen = min(texts, key=lambda c: digest("visible-caption", r["source"]["imgid"], c["sentid"]))
        visible.append({**image_row(r), **caption(chosen)})
    dump_rows(train_dir / "train_L.jsonl", visible)
    dump_rows(train_dir / "train_U.jsonl", map(image_row, u))
    dump_rows(train_dir / "train_images.jsonl", (image_row(r) for r in rows if r["split"].startswith("train_")))

    all_ids = [r["caption_id"] for r in visible]
    visible_text = {normalized(r["text"]) for r in visible}
    dup_text = {}
    for s in ("validation", "test"):
        img_rows, query_rows = [], []
        for r in rows:
            if r["split"] != s:
                continue
            texts = [caption(c) for c in r["source"]["sentences"]]
            require(len(texts) == 5, "Expected five captions on every evaluation image")
            ids = [c["caption_id"] for c in texts]
            all_ids.extend(ids)
            img_rows.append({**image_row(r), "caption_ids": ids})
            query_rows.extend({**c, "image_id": r["image_id"]} for c in texts)
        dump_rows(eval_dir / f"{s}_images.jsonl", img_rows)
        dump_rows(eval_dir / f"{s}_queries.jsonl", query_rows)
        normalized_counts = Counter(normalized(q["text"]) for q in query_rows)
        dup_text[s] = dict(queries=len(query_rows),
                           exact_visible_l_overlap=sum(normalized(q["text"]) in visible_text for q in query_rows),
                           exact_within_eval_repeat=sum(n for n in normalized_counts.values() if n > 1))
    require(len(set(all_ids)) == len(all_ids), "Pseudonymous caption ID collision")

    exact_groups = defaultdict(list)
    for r in rows:
        exact_groups[r["rgb_sha256"]].append({"image_id": r["image_id"], "split": r["split"]})
    exact = [{"rgb_sha256": key, "members": v} for key, v in exact_groups.items() if len(v) > 1]
    near = find_near(rows)
    dump_rows(audit_dir / "excluded_train_pixel_duplicates.jsonl", excluded)
    dump_rows(audit_dir / "exact_rgb_groups.jsonl", exact)
    dump_rows(audit_dir / "near_duplicate_candidates.jsonl", near)
    dump_rows(audit_dir / "source_index.jsonl", ({**image_row(r), "source_imgid": r["source"]["imgid"],
              "source_filename": r["source"]["filename"], "source_split": r["source"]["split"],
              "split": r["split"], "rgb_sha256": r["rgb_sha256"]} for r in rows))
    manifests = sorted(p for folder in (train_dir, eval_dir, audit_dir) for p in folder.glob("*.jsonl"))
    receipt = dict(status="complete", version=VERSION, original_splits=RAW_SPLITS, prepared_splits=expected,
                   full_val_and_test=True, source_image_count=len(members), train_fraction_l=N_L / N_TRAIN,
                   train_fraction_of_karpathy_train=N_TRAIN / RAW_SPLITS["train"],
                   selection="versioned SHA-256 source image ID; take 3440 unique-pixel train rows, then choose 344 L with independent salt and 1 caption per L by ID hash",
                   excluded_train_pixel_duplicates=dict(Counter(r["reason"] for r in excluded)),
                   exact_pixel_groups=len(exact), cross_partition_near_dhash_candidates=len(near),
                   near_distance=NEAR_DISTANCE, audit_is_candidate_not_verified_near_duplicates=True,
                   text_audit=dup_text, rgb_sizes=dict(Counter(r["size"] for r in rows)),
                   archive_image=dict(url=IMAGE_URL, sha256=IMAGE_SHA, bytes=images.stat().st_size),
                   archive_caption=dict(url=CAPTION_URL, sha256=CAPTION_SHA, bytes=captions.stat().st_size),
                   manifest_sha256={p.relative_to(staging).as_posix(): sha(p) for p in manifests})
    (audit_dir / "report.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.rename(out)
    print({k: receipt[k] for k in ("prepared_splits", "excluded_train_pixel_duplicates", "exact_pixel_groups",
                                  "cross_partition_near_dhash_candidates", "text_audit")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, default=HERE / "source" / "flickr30k-images.zip")
    p.add_argument("--captions", type=Path, default=HERE / "source" / "caption_datasets.zip")
    p.add_argument("--out", type=Path, default=HERE / "prepared")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    prepare(a.images, a.captions, a.out, a.workers)
