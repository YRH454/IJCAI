"""CPU-only donor crop bank for already selected, literal V3 phrases.

The only decoded images are labeled training donors. A supported anchor is a
local CLIP hypothesis; it is not annotated ground truth or an accepted U pair.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import os
from pathlib import Path

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from .transfer_data import DATASETS, MODELS, OUT, check, load, pixelbox, read, root, save, tensor_save
from .transfer_v2_evidence import COLORS, _normalized_object, _parent_texts, _rivals_for
from .transfer_match import color_evidence
from .transfer_v2_regions import METHOD as PROPOSAL_METHOD, WEIGHTS_SHA256 as PROPOSAL_WEIGHTS, propose_many

FULL = (0., 0., 1., 1.)
PAD = (123, 117, 104)
RULES = dict(box_limit=8, local_floor=.185, local_margin=.012, whole_slack=.025,
             rival_margin=.005, parent_margin=.004, negative_overlap=.12,
             min_area=.075, context_area=.145, context_side=.25, color_pixels=.07)
# These prompts are plausibly visible alternatives, not extra labels.
SPECIAL_RIVALS = {
    "parking apron": ("terminal roof", "parking lot", "building rooftop"),
    "airfield apron": ("terminal roof", "parking lot", "building rooftop"),
    "apron": ("terminal roof", "parking lot", "building rooftop"),
    "railway station": ("stadium grandstand", "sports stadium", "parking lot"),
    "train station": ("stadium grandstand", "sports stadium", "parking lot"),
    "river": ("coast", "sea", "beach"),
    "river channel": ("coast", "sea", "beach"),
}

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            check()
            b = f.read(8 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)

def cropped(im,box):
    """Return a crop from normalized xyxy (including a full-image box)."""
    bounds = pixelbox(im.size,box)
    if not (0 <= bounds[0] < bounds[2] <= im.width and 0 <= bounds[1] < bounds[3] <= im.height):
        raise ValueError(f"Invalid projected box {box} for {im.size}")
    return im.crop(bounds)

class CpuClip:
    """Frozen local CLIP with the same aspect-preserving preprocessing as V2."""

    def __init__(self,batch_size=8):
        check()
        from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel
        self.path = MODELS/"clip"
        self.model = CLIPModel.from_pretrained(str(self.path),local_files_only=True,use_safetensors=True,
                                               trust_remote_code=False).eval().requires_grad_(False).to("cpu")
        self.proc = AutoImageProcessor.from_pretrained(str(self.path),local_files_only=True,use_fast=False)
        self.tok = AutoTokenizer.from_pretrained(str(self.path),local_files_only=True)
        self.batch_size = batch_size
        self.dim = int(self.model.config.projection_dim)

    @torch.inference_mode()
    def images(self,ims):
        ims = iter(ims)
        out = []
        while True:
            check()
            raw = list(itertools.islice(ims,self.batch_size))
            if not raw:
                break
            padded = [ImageOps.pad(i,(224,224),method=Image.Resampling.BICUBIC,color=PAD) for i in raw]
            try:
                px = self.proc(images=padded,return_tensors="pt")["pixel_values"]
                z = self.model.vision_model(pixel_values=px).pooler_output
                out.append(F.normalize(self.model.visual_projection(z).float(),dim=-1))
            finally:
                for p in padded:
                    p.close()
        return torch.cat(out).contiguous() if out else torch.empty((0,self.dim))

    @torch.inference_mode()
    def texts(self,texts):
        texts = iter(texts)
        out = []
        while True:
            check()
            ts = list(itertools.islice(texts,32))
            if not ts:
                break
            t = self.tok([x.lower() for x in ts],padding="max_length",truncation=True,
                         max_length=77,return_tensors="pt")
            z = self.model.text_model(**t).pooler_output
            out.append(F.normalize(self.model.text_projection(z).float(),dim=-1))
        return torch.cat(out).contiguous() if out else torch.empty((0,self.dim))

def requests(v3,ds):
    path = v3/ds
    inp = read(path/"input.json")
    mapping = read(path/"mapping.json")
    if mapping["source"] != inp["source"]:
        raise ValueError("V3 mapping and input provenance differ")
    provenance = read(path/"provenance.json")
    if provenance["source"] != inp["source"] or provenance["images"] != len(inp["u"]):
        raise ValueError("V3 text provenance and input manifest differ")
    by_span = {(x["donor"],x["source_span"]):x for x in provenance["records"]}
    if len(by_span) != len(provenance["records"]):
        raise ValueError("Duplicate donor spans in V3 text provenance")
    by_donor = defaultdict(dict)
    uses = Counter()
    for c in mapping["pairs"]:
        j = c["donor"]
        s = c["source_span"]
        donor = inp["l"][j]
        p = by_span[j,s]
        start = p["start"]
        phrase = c["phrase"]
        if (c["source_image"] != donor["image_id"] or c["source_caption"] != donor["caption_id"]
                or not p["accepted"] or p["kind"] != c["kind"] or start is None
                or donor["text"][start:start+len(s)] != s or phrase != s.casefold()):
            raise ValueError(f"Invalid literal training donor provenance: {ds} {j}")
        by_donor[j][s] = dict(phrase=phrase,source_span=s,kind=p["kind"],head=p["head"],
                             needs_context=p["needs_context"],start=start)
        uses[j,s] += 1
    for j,entries in by_donor.items():
        for s,r in entries.items():
            r["references"] = uses[j,s]
    return inp,by_donor

def comparison_texts(phrase,head,kind):
    rivals = _rivals_for(phrase,head,kind,{})
    rivals = tuple(dict.fromkeys((*rivals,*SPECIAL_RIVALS.get(_normalized_object(head),()))))
    parents = tuple(_parent_texts(phrase,head,kind)) if kind != "object" else ()
    return parents,tuple(t for t in rivals if t != phrase)

def overlap_fraction(a,b):
    """Intersection / smaller box area, so a covered subcrop is not a negative."""
    xi = max(0.,min(a[2],b[2])-max(a[0],b[0]))
    yi = max(0.,min(a[3],b[3])-max(a[1],b[1]))
    sa = (a[2]-a[0])*(a[3]-a[1])
    sb = (b[2]-b[0])*(b[3]-b[1])
    return xi*yi/min(sa,sb)

def score_anchor(r,boxes,feature,path,text_vectors):
    phrase = r["phrase"]
    z = feature @ text_vectors[phrase]
    parents,rivals = comparison_texts(phrase,r["head"],r["kind"])
    p_scores = feature @ torch.stack([text_vectors[t] for t in parents]).T if parents else None
    r_scores = feature @ torch.stack([text_vectors[t] for t in rivals]).T if rivals else None
    result = dict(**r,pos=None,negatives=[],score=None,spatial_margin=None,rival_margin=None,
                  parent_margin=None,whole_score=float(z[0]),status="no_proposal")
    if len(boxes) == 1:
        return result
    near = {}
    items = sorted(range(1,len(boxes)),key=lambda i:(-float(z[i]),i))
    for k in items:
        box=boxes[k]
        w,h=box[2]-box[0],box[3]-box[1]
        contextual = r["needs_context"] or r["kind"]=="activity"
        far = [i for i in range(1,len(boxes)) if i!=k and overlap_fraction(box,boxes[i])<=RULES["negative_overlap"]]
        score=float(z[k])
        sm=score-max(float(z[i]) for i in far) if far else None
        rm=score-float(r_scores[k].max()) if rivals else None
        pm=score-float(p_scores[k].max()) if parents else None
        artifact=dict(score=score,spatial_margin=sm,rival_margin=rm,parent_margin=pm,
                      strongest_rival=rivals[int(r_scores[k].argmax())] if rivals else None)
        if score<RULES["local_floor"] or score<float(z[0])-RULES["whole_slack"]:
            reason="weak_text_evidence"
        elif w*h<RULES["min_area"] or (contextual and
                                      (min(w,h)<RULES["context_side"] or w*h<RULES["context_area"])):
            reason="insufficient_extent"
        elif sm is None:
            reason="no_disjoint_view"
        elif sm<RULES["local_margin"]:
            reason="ambiguous_location"
        elif rm is not None and rm<RULES["rival_margin"]:
            reason="ambiguous_rival"
        elif pm is not None and pm<RULES["parent_margin"]:
            reason="weak_refinement"
        elif r["kind"]=="color" and (phrase.split()[0] not in COLORS or
                 color_evidence(path,box,phrase.split()[0])<RULES["color_pixels"]):
            reason="insufficient_color_pixels"
        else:
            return {**result,**artifact,"pos":k,"negatives":far,"status":"supported"}
        if not near:
            near = {**artifact,"status":reason,"diagnostic_view":k}
    return {**result,**near}

def locate(base,ids,inp,wanted,model,vectors):
    ims = []
    try:
        for j in ids:
            check()
            path=(base/inp["l"][j]["image_path"]).resolve()
            if not path.is_relative_to(base):
                raise ValueError("Donor path escapes dataset")
            with Image.open(path) as im:
                ims.append(im.convert("RGB"))
        proposals = propose_many(ims,limit=RULES["box_limit"],batch_size=8)
        for j,im,regions in zip(ids,ims,proposals):
            check()
            boxes=[FULL,*regions]
            patches=[cropped(im,b) for b in boxes]
            try:
                feature=model.images(patches)
            finally:
                for q in patches:
                    q.close()
            if not torch.isfinite(feature).all():
                raise ValueError(f"Nonfinite frozen crop features for donor {j}")
            item=inp["l"][j]
            path=base/item["image_path"]
            anchors=[score_anchor(r,boxes,feature,path,vectors) for _,r in sorted(wanted[j].items())]
            yield dict(donor=j,image_id=item["image_id"],caption_id=item["caption_id"],boxes=boxes,
                       feature=feature,anchors=anchors)
    finally:
        for im in ims:
            im.close()

def build(ds,v3,model,weights,limit=None,donor=None,shard_size=12):
    inp,wanted = requests(v3,ds)
    ids=sorted(wanted)
    mode = ""
    if donor is not None:
        ids=[donor]
        mode=f"_smoke_donor_{donor:06d}"
    elif limit is not None:
        ids=ids[:limit]
        mode=f"_smoke_{limit:06d}"
    if not ids or any(j not in wanted for j in ids):
        raise ValueError(f"No referenced donors selected in {ds}")
    bank=OUT/ds/("donor_bank"+mode)
    holder=bank/"shards"
    holder.mkdir(exist_ok=True,parents=True)
    manifest=bank/"manifest.json"
    meta=dict(schema="donor-anchor-cpu-clip-v1",dataset=ds,donor_ids=ids,source=inp["source"],
              v3_mapping_sha256=sha256(v3/ds/"mapping.json"),clip_model_weights_sha256=weights,
              proposal_method=PROPOSAL_METHOD,proposal_weights_sha256=PROPOSAL_WEIGHTS,
              rules=RULES,feature_dim=model.dim,shard_size=shard_size)
    if manifest.exists():
        old=read(manifest)
        if old["inputs"] != meta:
            raise ValueError(f"Donor manifest changed: {manifest}")
    else:
        save(manifest,dict(inputs=meta,complete=False,shards=[],done=0))
    prompts=set()
    for j in ids:
        for a in wanted[j].values():
            prompts.add(a["phrase"])
            p,r=comparison_texts(a["phrase"],a["head"],a["kind"])
            prompts.update(p)
            prompts.update(r)
    prompts=sorted(prompts)
    vectors=dict(zip(prompts,model.texts(prompts)))
    if len(vectors)!=len(prompts):
        raise ValueError("Incomplete text embeddings")
    base=root(ds).resolve()
    consumed=[]; status=Counter(); refs=Counter()
    protocol=hashlib.sha256(repr(meta).encode("utf8")).hexdigest()
    for start in range(0,len(ids),shard_size):
        check()
        ix=ids[start:start+shard_size]
        target=holder/f"{start:06d}.pt"
        if target.exists():
            p=load(target)
            if p["protocol"]!=protocol or [r["donor"] for r in p["donors"]]!=ix:
                raise ValueError(f"Refusing to mix stale donor shards: {target}")
        else:
            p=dict(protocol=protocol,donors=list(locate(base,ix,inp,wanted,model,vectors)))
            tensor_save(target,p)
        consumed.append(f"shards/{target.name}")
        for a in (a for q in p["donors"] for a in q["anchors"]):
            status[a["status"]]+=1
            refs[a["status"]]+=a["references"]
        done=start+len(ix)
        save(manifest,dict(inputs=meta,complete=done==len(ids),done=done,shards=consumed,
                           anchor_status=dict(status),pair_reference_status=dict(refs)))
        print(f"donor anchors {ds} {done}/{len(ids)} spans {sum(status.values())} supported {status['supported']}",
              flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",nargs="*",metavar="DATASET",help="One or more of: "+", ".join(DATASETS))
    smoke=p.add_mutually_exclusive_group()
    smoke.add_argument("--limit",type=int)
    smoke.add_argument("--donor",type=int)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--shard-size",type=int,default=12)
    args=p.parse_args()
    if any(ds not in DATASETS for ds in args.datasets):
        p.error("dataset must be one of: "+", ".join(DATASETS))
    if not 1<=args.threads<=4 or args.shard_size<1 or (args.limit is not None and args.limit<1):
        p.error("threads must be 1–4, shard size and limit positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    v3=Path(os.environ["REGION_V3"]).resolve()
    if OUT==v3 or OUT.is_relative_to(v3):
        raise ValueError("Use an output directory separate from V3")
    model=CpuClip()
    weights=sha256(model.path/"model.safetensors")
    for ds in args.datasets or DATASETS:
        build(ds,v3,model,weights,args.limit,args.donor,args.shard_size)

if __name__=="__main__":
    main()

