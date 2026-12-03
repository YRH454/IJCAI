"""Read one small batch from a prepared training mapping and exercise the reference model on CPU."""
import argparse
from itertools import islice
import json
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoTokenizer

from .evidence import verified_scenes
from .model import EvidenceRetrievalStudent, ViewTextBatch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="Local fixed-resolution SigLIP 2 checkpoint")
    ap.add_argument("--records", type=Path, required=True, help="Directory with input.json and verified_sets.json")
    ap.add_argument("--images", type=Path, required=True, help="Base for the relative image_path in input.json")
    args = ap.parse_args()
    inputs, mapping = [json.loads((args.records/p).read_bytes()) for p in ("input.json","verified_sets.json")]
    scenes = list(islice(verified_scenes(inputs,mapping), 2))
    labeled = inputs["l"][:2]
    if min(len(labeled),len(scenes)) < 2:
        raise ValueError("This example needs two labeled images and two accepted U images")
    torch.set_num_threads(2)
    model = EvidenceRetrievalStudent.from_local(args.model).eval()
    proc = AutoImageProcessor.from_pretrained(str(args.model), local_files_only=True, use_fast=False)
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)

    def image(path):
        with Image.open(args.images/path) as im:
            return im.convert("RGB")

    def batch(pics, lines, keys, concepts=None):
        return ViewTextBatch(proc(images=pics,return_tensors="pt")["pixel_values"],
                             tok(lines,return_tensors="pt",truncation=True,padding="max_length",max_length=64),
                             keys,concepts)

    by_id = {q["image_id"]:q["image_path"] for q in inputs["u"]}
    u = [image(by_id[q.image_id]) for q in scenes]
    crops, phrases = [], []
    for im, scene in zip(u,scenes):
        for f in scene.facts:
            xyxy = tuple(round(v*n) for v,n in zip(f.target_box, im.size*2))
            crops.append(im.crop(xyxy))
            phrases.append(f.span.casefold())
    lines = [r["text"] for r in labeled]
    l = batch([image(r["image_path"]) for r in labeled],lines,[t.casefold().strip() for t in lines])
    s = batch(u,[q.caption for q in scenes],[q.signature for q in scenes],[q.concepts for q in scenes])
    r = batch(crops,phrases,phrases)
    with torch.inference_mode():
        out = model(l,s,r)
    print(json.dumps({"labeled_images":len(labeled),"pseudo_images":len(scenes),"region_pairs":len(crops),
                      "forward_losses":{k:float(v) for k,v in out.items()},"optimizer_steps":0}))


if __name__ == "__main__":
    main()
