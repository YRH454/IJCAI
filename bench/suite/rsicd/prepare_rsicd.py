"""Fetch genuine RSICD and write isolated manifests for the 10% retrieval benchmark."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import hashlib
import json
import subprocess
import unicodedata


HERE = Path(__file__).resolve().parent
PROTOCOL = "rsicd-ijcai-20261202-v1"
REPO = "arampacha/rsicd"
REVISION = "820466c8716e3ccdacde5cb2eb15a2f0f11ccdfe"
ORIGINAL_REVISION = "fc33b4555e4baa4d2f05ff0449479c89da2eeac2"
ORIGINAL = "https://github.com/201528014227051/RSICD_optimal"
ANNOTATION_URL = ("https://raw.githubusercontent.com/201528014227051/RSICD_optimal/"
                  f"{ORIGINAL_REVISION}/dataset_rsicd.json")
ORIGINAL_BLOB = "26191a073741a67dfe3c1a03ffc90d8002c496ad"
SHARDS = {
    "train": (419352658, "637ce48273746c9a9bc7ea65f84bdcc0173257243f5ab6ae3258e013b58f8310"),
    "valid": (51570764, "06ef6d6a455a0c80667e93e490a0e9603ded172c45106c67bcaa4997fa865b91"),
    "test": (55076866, "e707fd90b59fe22a9a222d48b969226715f3eccf78e2b0f382f0a5565a98acda"),
}
SPLITS = {"train": "train", "valid": "val", "test": "test"}
COUNTS = {"train": 8734, "val": 1094, "test": 1093}
N_L = 873
SOURCE_FILES = {f"{s}.parquet": (
        f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{s}-00000-of-00001.parquet?download=true",
        n, digest) for s, (n, digest) in SHARDS.items()}
SOURCE_FILES["official_annotations.json"] = (ANNOTATION_URL, 12470775,
                                              "5e342037d469d074711676bdb9c02b6942a624530b1959d24d2734e68af9cede")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def download(source):
    source.mkdir(parents=True, exist_ok=True)

    def fetch(spec):
        name, (url, length, digest) = spec
        dest = source / name
        if not dest.exists():
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "20",
                            "--max-time", "360", url, "-o", str(part)], check=True)
            checked(part.stat().st_size == length and sha256(part) == digest, f"Unexpected download: {name}")
            part.rename(dest)
        else:
            checked(dest.stat().st_size == length and sha256(dest) == digest, f"Wrong existing source: {name}")
        print(f"Verified {name}: {length} bytes, SHA-256 {digest}", flush=True)

    with ThreadPoolExecutor(max_workers=len(SOURCE_FILES)) as pool:
        list(pool.map(fetch, SOURCE_FILES.items()))


def token(scope, key):
    return hashlib.sha256(f"{PROTOCOL}\0{scope}\0{key}".encode()).hexdigest()


def normalized(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return text.rstrip(".!?").rstrip() or text


def has_words(text):
    return any(c.isalnum() for c in normalized(text))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dump_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_annotations(source):
    raw = (source / "official_annotations.json").read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    checked(blob == ORIGINAL_BLOB, "Official Git annotation blob disagrees")
    records = json.loads(raw)["images"]
    checked(Counter(r["split"] for r in records) == COUNTS, "Unexpected official RSICD splits")
    checked(len({r["imgid"] for r in records}) == len(records), "Image IDs are not unique")
    checked(len({r["filename"] for r in records}) == len(records), "Official filenames are not unique")
    result = {}
    cids = set()
    for r in records:
        checked(len(r["sentences"]) == 5, f"Expected five source captions: {r['filename']}")
        iid = "rs_" + token("image", r["imgid"])[:20]
        captions = []
        for item in r["sentences"]:
            cid = "cap_" + token("caption", item["sentid"])[:20]
            checked(cid not in cids and item["imgid"] == r["imgid"] and normalized(item["raw"]),
                    f"Malformed or duplicate source caption at {r['filename']}")
            cids.add(cid)
            captions.append(dict(caption_id=cid, text=item["raw"].strip()))
        result[r["filename"]] = dict(image_id=iid, source_imgid=r["imgid"], source_filename=r["filename"],
                                     author_split=r["split"], captions=captions)
    checked(len({r["image_id"] for r in result.values()}) == len(records), "Opaque image ID collision")
    return result


def materialize(source, stage, by_filename):
    import pyarrow.parquet as pq
    from PIL import Image

    staging_images = stage / "image_staging"
    staging_images.mkdir()
    seen = set()
    verified = Counter()
    shapes = Counter()

    def decode(pair):
        item, entry = pair
        packed = item["image"]["bytes"]
        checked(isinstance(packed, bytes) and packed, f"Missing image bytes: {entry['source_filename']}")
        with Image.open(BytesIO(packed)) as im:
            rgb = im.convert("RGB")
        pixels = rgb.tobytes()
        shape = f"{rgb.width}x{rgb.height}"
        # Construct the output from pixels so EXIF/IPTC/category paths do not survive.
        stripped = Image.frombytes("RGB", rgb.size, pixels)
        stripped.save(staging_images / (entry["image_id"] + ".png"), format="PNG", compress_level=1)
        return shape, hashlib.sha256(shape.encode() + b"\0" + pixels).hexdigest()

    with ThreadPoolExecutor(max_workers=5) as pool:
        for mirror, official in SPLITS.items():
            p = pq.ParquetFile(source / (mirror + ".parquet"))
            checked(p.metadata.num_rows == COUNTS[official], f"Mirror row count differs in {mirror}")
            for batch in p.iter_batches(batch_size=96, columns=["filename", "captions", "image"]):
                pairs = []
                for item in batch.to_pylist():
                    path = PurePosixPath(item["filename"])
                    fname = path.name
                    checked(path.parent == PurePosixPath("rsicd_images"), f"Unexpected mirror path: {path}")
                    entry = by_filename.get(fname)
                    checked(entry is not None and entry["author_split"] == official and fname not in seen,
                            f"Mirror file missing, duplicated, or in different split: {fname}")
                    seen.add(fname)
                    expected = [c["text"] for c in entry["captions"]]
                    actual = [c.strip() for c in item["captions"]]
                    checked(len(actual) == 5, f"Mirror caption count differs: {fname}")
                    verified[mirror + "_files"] += 1
                    verified[mirror + "_captions"] += len(actual)
                    if Counter(actual) != Counter(expected):
                        verified[mirror + "_files_with_edited_caption_text"] += 1
                    if not any(has_words(c) for c in expected):
                        verified[mirror + "_files_with_no_alphanumeric_caption"] += 1
                    pairs.append((item, entry))
                for (_, entry), (shape, image_hash) in zip(pairs, pool.map(decode, pairs)):
                    shapes[shape] += 1
                    entry["rgb_sha256"] = image_hash
                if len(seen) % 1000 < 96:
                    print(f"Verified and decoded {len(seen)}/{len(by_filename)} images", flush=True)
    checked(seen == set(by_filename), "At least one official image is missing in mirror")
    return staging_images, verified, shapes


def pick_l(rows, n):
    groups = defaultdict(list)
    for r in rows:
        groups[r["rgb_sha256"]].append(r["image_id"])
    out = set()
    for key in sorted(groups, key=lambda k: token("select-l-group", k)):
        if len(out) + len(groups[key]) <= n:
            out.update(groups[key])
        if len(out) == n:
            break
    checked(len(out) == n, "Could not attain frozen L target without crossing identical images")
    return out


def write_prepared(stage, rows, staging_images):
    train, evaluation, audit = (stage / k for k in ("model_input", "evaluation", "audit"))
    (train / "images").mkdir(parents=True)
    (evaluation / "images").mkdir(parents=True)
    audit.mkdir()
    rgb_groups = defaultdict(list)
    for r in rows:
        rgb_groups[r["rgb_sha256"]].append(r)
    exact = [group for group in rgb_groups.values() if len(group) > 1]
    val_hash = {r["rgb_sha256"] for r in rows if r["author_split"] == "val"}
    test_hash = {r["rgb_sha256"] for r in rows if r["author_split"] == "test"}
    training_rows = [r for r in rows if r["author_split"] == "train" and r["rgb_sha256"] not in (val_hash | test_hash)]
    l_ids = pick_l(training_rows, N_L)

    for r in rows:
        original, rgb = r["author_split"], r["rgb_sha256"]
        if original == "test":
            part = "test"
        elif original == "val":
            part = "validation" if rgb not in test_hash else "excluded_validation_pixel_overlap"
        elif rgb in val_hash or rgb in test_hash:
            part = "excluded_train_pixel_overlap"
        else:
            part = "train_L" if r["image_id"] in l_ids else "train_U"
        r["split"] = part
        target = staging_images / (r["image_id"] + ".png")
        if part.startswith("excluded"):
            target.unlink()
            continue
        d = train if part.startswith("train_") else evaluation
        dest = d / "images" / target.name
        target.rename(dest)
        r["image_path"] = dest.relative_to(stage).as_posix()
    staging_images.rmdir()

    def public(r):
        return {k: r[k] for k in ("image_id", "image_path")}

    by_split = defaultdict(list)
    for r in sorted(rows, key=lambda x: x["image_id"]):
        by_split[r["split"]].append(r)
    labeled = {}
    for r in by_split["train_L"]:
        usable = [c for c in r["captions"] if has_words(c["text"])]
        checked(bool(usable), f"No text in any original caption for labeled image {r['image_id']}")
        labeled[r["image_id"]] = min(usable, key=lambda c: token("visible-caption", c["caption_id"]))
    dump_rows(train / "train_L.jsonl", ({**public(r), **labeled[r["image_id"]]} for r in by_split["train_L"]))
    dump_rows(train / "train_U.jsonl", (public(r) for r in by_split["train_U"]))
    dump_rows(train / "train_images.jsonl", (public(r) for r in sorted(training_rows, key=lambda x: x["image_id"])))
    seen_l = {normalized(c["text"]) for c in labeled.values()}
    seen_train = {normalized(c["text"]) for r in training_rows for c in r["captions"]}
    text_audit = {}
    for part in ("validation", "test"):
        queries = [{"image_id": r["image_id"], **c} for r in by_split[part] for c in r["captions"]]
        same_text = defaultdict(Counter)
        for q in queries:
            same_text[normalized(q["text"])][q["image_id"]] += 1
        stats = Counter(queries=len(queries))
        audit_rows = []
        for q in queries:
            text = normalized(q["text"])
            count, distinct = sum(same_text[text].values()), len(same_text[text])
            stats["non_alphanumeric_queries"] += int(not has_words(q["text"]))
            flags = {"seen_in_visible_l": text in seen_l,
                     "seen_in_any_train_source": text in seen_train,
                     "repeated_within_eval": count > 1,
                     "repeated_across_eval_images": distinct > 1}
            for key, yes in flags.items():
                stats[key] += int(yes)
            if any(flags.values()):
                audit_rows.append({"caption_id": q["caption_id"], "image_id": q["image_id"], **flags,
                                   "eval_same_text_count": count, "eval_distinct_image_count": distinct})
        dump_rows(evaluation / f"{part}_queries.jsonl", queries)
        dump_rows(evaluation / f"{part}_images.jsonl", (
            {**public(r), "caption_ids": [c["caption_id"] for c in r["captions"]]} for r in by_split[part]))
        dump_rows(audit / f"{part}_duplicate_text_queries.jsonl", audit_rows)
        text_audit[part] = dict(stats)

    cross_before = sum(len({r["author_split"] for r in g}) > 1 for g in exact)
    cross_after = sum(len({r["split"] for r in g if not r["split"].startswith("excluded_")}) > 1 for g in exact)
    checked(cross_after == 0, "Identical pixels crossed a materialized partition")
    dump_rows(audit / "exact_rgb_groups.jsonl", (
        {"rgb_sha256": g[0]["rgb_sha256"], "members": [{k: r[k] for k in ("image_id", "author_split", "split")} for r in g]}
        for g in exact))
    dump_rows(audit / "source_index.jsonl", ({k: r[k] for k in (
        "image_id", "source_imgid", "source_filename", "author_split", "split", "rgb_sha256")} for r in rows))
    return {"prepared_splits": {k: len(v) for k, v in by_split.items()},
            "exact_pixel_groups": len(exact), "exact_pixel_cross_source_splits": cross_before,
            "exact_pixel_cross_prepared_splits": cross_after, "text_check": text_audit,
            "manifest_sha256": {p.relative_to(stage).as_posix(): sha256(p) for d in (train, evaluation) for p in d.glob("*.jsonl")}}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=HERE / "source")
    ap.add_argument("--out", type=Path, default=HERE / "prepared")
    ap.add_argument("--download", action="store_true", help="Fetch or checksum existing pinned source files before preparing")
    args = ap.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if args.download:
        download(source)
    stage = out.with_name(out.name + ".preparing")
    checked(not out.exists() and not stage.exists(), "Preparation refuses to overwrite an existing output or staging directory")
    checksums = {}
    for name, (url, length, digest) in SOURCE_FILES.items():
        p = source / name
        checked(p.stat().st_size == length and sha256(p) == digest, f"Unexpected pinned source file {name}")
        checksums[name] = {"url": url, "bytes": length, "sha256": digest}
    annotations = read_annotations(source)
    stage.mkdir(parents=True)
    staging_images, verified, shapes = materialize(source, stage, annotations)
    receipt = write_prepared(stage, list(annotations.values()), staging_images)
    dump(stage / "audit" / "report.json", {"status": "complete", "split_version": PROTOCOL,
        "official_repo": ORIGINAL, "official_revision": ORIGINAL_REVISION, "official_annotation_git_blob": ORIGINAL_BLOB,
        "caption_source": "author Git dataset_rsicd.json raw; Hugging Face text is audited but excluded",
        "mirror": REPO, "mirror_revision": REVISION, "sources": checksums, "official_splits": COUNTS,
        "mirror_verified_against_official": dict(verified), "rgb_sizes": dict(shapes), **receipt})
    stage.rename(out)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
