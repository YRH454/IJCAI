"""Prepare the author RSITMD ZIP for a fixed, image-level semi-supervised split."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import re
from pathlib import Path, PurePosixPath
import zipfile

from PIL import Image


SPLIT_VERSION = "rsitmd-ijcai-20261201-v1"
ARCHIVE_SIZE = 596_108_454
EXPECTED_AUTHOR_SPLITS = {"train": 4291, "test": 452}
N_VAL = 856
N_L = 344
DHASH_NEAR_LIMIT = 8  # Combined horizontal/vertical distance across two 64-bit hashes.


def digest(*parts):
    return hashlib.sha256("\0".join((SPLIT_VERSION, *map(str, parts))).encode()).hexdigest()


def dump_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def pixel_hash(image):
    w, h = image.size
    geom = f"RGB:{w}x{h}\0".encode()
    return hashlib.sha256(geom + image.tobytes()).hexdigest()


def difference_hash(image):
    gray = image.convert("L")
    xs = gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    ys = gray.resize((8, 9), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (xs[y * 9 + x] > xs[y * 9 + x + 1])
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (ys[y * 8 + x] > ys[(y + 1) * 8 + x])
    return result


def pick_whole_groups(rows, count, purpose):
    groups = defaultdict(list)
    for row in rows:
        groups[row["rgb_sha256"]].append(row)
    chosen = set()
    for group in sorted(groups.values(), key=lambda g: digest(purpose, *sorted(r["image_id"] for r in g))):
        if len(chosen) + len(group) <= count:
            chosen.update(x["image_id"] for x in group)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"Cannot select {count} whole pixel groups for {purpose}")


def public_row(row):
    return {"image_id": row["image_id"], "image_path": row["image_path"]}


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def prepare(archive_path, out):
    if out.exists():
        raise FileExistsError(f"Frozen output already exists: {out}")
    staging = out.with_name(out.name + ".preparing")
    staging.mkdir(parents=True)
    train_dir = staging / "model_input"
    eval_dir = staging / "evaluation"
    audit_dir = staging / "audit"
    for directory in (train_dir, eval_dir, audit_dir):
        directory.mkdir()

    raw_rows = []
    shapes = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        source = json.loads(archive.read("dataset_RSITMD.json"))["images"]
        if Counter(x["split"] for x in source) != EXPECTED_AUTHOR_SPLITS:
            raise ValueError("Unexpected author train/test counts")
        if len({x["imgid"] for x in source}) != len(source):
            raise ValueError("Source has repeated image IDs")
        image_members = {n for n in archive.namelist() if n.lower().endswith(".tif")}
        if image_members != {"images/" + x["filename"] for x in source}:
            raise ValueError("ZIP member and annotation names do not match")
        for i, src in enumerate(source, 1):
            name = str(src["filename"])
            if PurePosixPath(name).name != name or chr(92) in name:
                raise ValueError(f"Invalid image member name: {name}")
            image_id = "rs_" + digest("image", src["imgid"])[:20]
            orig = archive.read("images/" + name)  # ZipFile verifies the member CRC.
            with Image.open(io.BytesIO(orig)) as original:
                rgb_data = original.convert("RGB")
            rgb = Image.frombytes("RGB", rgb_data.size, rgb_data.tobytes())
            shapes[f"{rgb.width}x{rgb.height}"] += 1
            tmp_path = staging / (image_id + ".png")
            rgb.save(tmp_path, format="PNG", compress_level=3)
            texts = []
            for item in src["sentences"]:
                if not isinstance(item["raw"], str) or not normalized(item["raw"]):
                    raise ValueError(f"Empty author caption on {image_id}")
                texts.append({"caption_id": "cap_" + digest("caption", item["sentid"])[:20], "text": item["raw"].strip()})
            if len(texts) != 5:
                raise ValueError(f"Expected five author captions on {image_id}")
            raw_rows.append({
                "image_id": image_id, "source_filename": name, "source_imgid": src["imgid"],
                "author_split": src["split"], "rgb_sha256": pixel_hash(rgb),
                "dhash": difference_hash(rgb), "captions": texts,
            })
            if i % 1000 == 0:
                print(f"Decoded {i}/{len(source)} images", flush=True)
    if len({r["image_id"] for r in raw_rows}) != len(raw_rows):
        raise ValueError("Opaque image ID collision")
    caption_ids = [c["caption_id"] for r in raw_rows for c in r["captions"]]
    if len(set(caption_ids)) != len(caption_ids):
        raise ValueError("Caption ID collision")

    official_train = [r for r in raw_rows if r["author_split"] == "train"]
    val_ids = pick_whole_groups(official_train, N_VAL, "validation-group")
    train = [r for r in official_train if r["image_id"] not in val_ids]
    l_ids = pick_whole_groups(train, N_L, "labeled-group")
    for image_dir in (train_dir / "images", eval_dir / "images"):
        image_dir.mkdir()
    for r in raw_rows:
        image_id = r["image_id"]
        if r["author_split"] == "test":
            r["split"] = "test"
        elif image_id in val_ids:
            r["split"] = "validation"
        else:
            r["split"] = "train_L" if image_id in l_ids else "train_U"
        directory = train_dir if r["split"].startswith("train_") else eval_dir
        new_path = directory / "images" / (image_id + ".png")
        (staging / (image_id + ".png")).replace(new_path)
        r["image_path"] = new_path.relative_to(staging).as_posix()

    by_id = sorted(raw_rows, key=lambda r: r["image_id"])
    by_split = {s: [r for r in by_id if r["split"] == s] for s in ("train_L", "train_U", "validation", "test")}
    expected = {"train_L": 344, "train_U": 3091, "validation": 856, "test": 452}
    if {s: len(v) for s, v in by_split.items()} != expected:
        raise ValueError("Output split counts do not match the frozen protocol")
    selected = {
        r["image_id"]: min(r["captions"], key=lambda c: digest("visible-caption", r["image_id"], c["caption_id"]))
        for r in by_split["train_L"]
    }

    dump_rows(train_dir / "train_L.jsonl", ({**public_row(r), **selected[r["image_id"]]} for r in by_split["train_L"]))
    dump_rows(train_dir / "train_U.jsonl", (public_row(r) for r in by_split["train_U"]))
    dump_rows(train_dir / "train_images.jsonl", (public_row(r) for r in by_id if r["split"].startswith("train_")))
    visible_texts = {normalized(c["text"]) for c in selected.values()}
    train_source_texts = {normalized(c["text"]) for r in train for c in r["captions"]}
    shared_summary = {}
    for split in ("validation", "test"):
        rows = by_split[split]
        counts = Counter(normalized(c["text"]) for r in rows for c in r["captions"])
        queries = [
            {**c, "image_id": r["image_id"]}
            for r in rows for c in r["captions"]
        ]
        dump_rows(eval_dir / (split + "_images.jsonl"), (
            {**public_row(r), "caption_ids": [c["caption_id"] for c in r["captions"]]} for r in rows
        ))
        dump_rows(eval_dir / (split + "_queries.jsonl"), queries)
        shared_rows = []
        for q in queries:
            key = normalized(q["text"])
            if counts[key] > 1 or key in train_source_texts:
                shared_rows.append({
                    "caption_id": q["caption_id"], "image_id": q["image_id"],
                    "seen_in_visible_l": key in visible_texts, "seen_in_any_train_source": key in train_source_texts,
                    "eval_same_text_count": counts[key],
                })
        dump_rows(audit_dir / (split + "_duplicate_text_queries.jsonl"), shared_rows)
        shared_summary[split] = {
            "queries": len(queries),
            "queries_with_text_seen_in_visible_l": sum(r["seen_in_visible_l"] for r in shared_rows),
            "queries_with_text_seen_in_any_train_source": sum(r["seen_in_any_train_source"] for r in shared_rows),
            "queries_sharing_exact_text_in_eval": sum(r["eval_same_text_count"] > 1 for r in shared_rows),
        }

    pixel_groups = defaultdict(list)
    for r in by_id:
        pixel_groups[r["rgb_sha256"]].append(r)
    exact = [
        {"rgb_sha256": d, "members": [{"image_id": r["image_id"], "split": r["split"]} for r in group]}
        for d, group in pixel_groups.items() if len(group) > 1
    ]
    dump_rows(audit_dir / "exact_rgb_groups.jsonl", exact)
    near = []
    for i, a in enumerate(by_id):
        for j in range(i + 1, len(by_id)):
            b = by_id[j]
            if a["rgb_sha256"] == b["rgb_sha256"]:
                continue
            dist = (a["dhash"] ^ b["dhash"]).bit_count()
            if dist <= DHASH_NEAR_LIMIT:
                near.append({
                    "image_id_a": a["image_id"], "image_id_b": b["image_id"],
                    "split_a": a["split"], "split_b": b["split"], "dhash_128_distance": dist,
                })
    dump_rows(audit_dir / "near_duplicate_candidates.jsonl", near)
    dump_rows(audit_dir / "source_index.jsonl", (
        {**public_row(r), **{k: r[k] for k in ("source_filename", "source_imgid", "author_split", "split", "rgb_sha256")}}
        for r in by_id
    ))
    with archive_path.open("rb") as f:
        archive_sha = hashlib.file_digest(f, "sha256").hexdigest()
    report = {
        "split_version": SPLIT_VERSION,
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha,
        "author_splits": EXPECTED_AUTHOR_SPLITS,
        "prepared_splits": expected,
        "rgb_sizes": dict(shapes),
        "exact_pixel_groups": len(exact),
        "exact_pixel_groups_crossing_splits": sum(len({r["split"] for r in g["members"]}) > 1 for g in exact),
        "near_duplicate_dhash_pairs": len(near),
        "near_duplicate_dhash_cross_split_pairs": sum(r["split_a"] != r["split_b"] for r in near),
        "near_duplicate_dhash_max_distance": DHASH_NEAR_LIMIT,
        "text_check": shared_summary,
        "model_input_path_root": "prepared directory, not the JSONL parent",
    }
    (audit_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(out)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.zip.stat().st_size != ARCHIVE_SIZE:
        ap.error("The author ZIP must contain exactly 596,108,454 bytes")
    prepare(args.zip, args.out)
