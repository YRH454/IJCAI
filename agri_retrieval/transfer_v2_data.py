"""Prepare frozen input manifests for the object-region transfer run."""
import os
import json
from pathlib import Path
import sys
import time
from PIL import Image
from .transfer_data import (
    DATASETS, OUT, check, digest, manifests, pixelbox, read, root, save
)
PREV = Path(os.environ["REGION_PREVIOUS"]).resolve()
PROPOSALS = 8

def setup(ds):
    d = OUT / ds
    if (d / "input.json").exists() and (d / "train_phrases.json").exists():
        return
    m = manifests(ds, "train")
    l, u = m["l"], m["u"]
    prev = read(PREV / ds / "input.json")
    assert l == prev["l"] and prev["source"] == m["manifest_sha256"]
    l_ids, u_ids = {r["image_id"] for r in l}, {r["image_id"] for r in u}
    assert len(l_ids) == len(l) and len(u_ids) == len(u) and not l_ids & u_ids
    assert all("text" not in r for r in u)
    u = sorted(u, key=lambda r: digest("region-first-v1|" + r["image_id"]))
    phrases = read(PREV / ds / "train_phrases.json")
    assert phrases["ids"] == [r["caption_id"] for r in l]
    save(d / "train_phrases.json", phrases)
    save(d / "input.json", dict(l=l, u=u, source=m["manifest_sha256"]))
    print("locked", ds, len(l), len(u), len(phrases["bank"]), flush=True)

def image_work(ds, split):
    d = OUT / ds
    if split == "train":
        return read(d / "input.json")["u"]
    m = manifests(ds, "validation")
    train = read(d / "input.json")
    train_ids = {x["image_id"] for x in train["l"] + train["u"]}
    assert not train_ids & {x["image_id"] for x in m["image_rows"]}
    return m["image_rows"]

def region_shards(ds, split, shard_size=128, await_cached=False):
    from . import transfer_v2_regions as proposals
    rows = image_work(ds, split)
    out = OUT / ds / (split + "_regions")
    base = root(ds)
    for i in range(0, len(rows), shard_size):
        check()
        part = rows[i:i+shard_size]
        ids = [r["image_id"] for r in part]
        dst = out / f"{i:06}.json"
        if await_cached and not dst.exists():
            t = time.monotonic() + 300
            while not dst.exists():
                check()
                if time.monotonic() >= t:
                    # An interrupted prefetcher must not prevent the main job
                    # from finishing. Both writers use the same frozen method.
                    break
                time.sleep(2)
        if dst.exists():
            assert read(dst)["ids"] == ids
        else:
            images = []
            for row in part:
                with Image.open(base / row["image_path"]) as src:
                    images.append(src.convert("RGB"))
            try:
                if hasattr(proposals, "propose_many"):
                    boxes = proposals.propose_many(images, limit=PROPOSALS)
                else:
                    boxes = [proposals.propose(im, limit=PROPOSALS) for im in images]
                boxes = [[tuple(float(f) for f in b) for b in bb
                          if min(pixelbox(im.size,b)[k+2]-pixelbox(im.size,b)[k] for k in (0,1))>=2]
                         for im,bb in zip(images,boxes)]
            finally:
                for im in images: im.close()
            assert len(boxes) == len(ids)
            assert all(len(bb) <= PROPOSALS and len({tuple(x) for x in bb}) == len(bb)
                       and all(0<=x0<x1<=1 and 0<=y0<y1<=1 and (x1-x0)*(y1-y0)<.96
                               for x0,y0,x1,y1 in bb) for bb in boxes)
            check()
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_suffix(f".{os.getpid()}.partial")
            tmp.write_text(json.dumps(dict(ids=ids,boxes=boxes),allow_nan=False),encoding="utf8")
            tmp.replace(dst)
            print("regions", ds, split, i+len(part), "/", len(rows), flush=True)
        yield i, part, dst

def get_regions(ds, split):
    return [(i,part,read(p)["boxes"]) for i,part,p in region_shards(ds,split)]

if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    command = sys.argv[1]
    if command == "setup":
        for ds in DATASETS:
            check()
            setup(ds)
    elif command == "propose":
        for ds in sys.argv[3:]:
            for _ in region_shards(ds, sys.argv[2]):
                pass
    else:
        raise SystemExit("expected setup or propose")

