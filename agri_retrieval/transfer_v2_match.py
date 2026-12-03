"""Find caption fragments with support in real object proposals, using train data only."""
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
import torch

from .transfer_data import MODELS_USED, OUT, check, load, pixelbox, read, root, save
from .transfer_encode import Encoder
from .transfer_match import color_evidence, iou
from .transfer_v2_data import PREV, region_shards

FULL = (0., 0., 1., 1.)
VIS_BATCH = 18
RULES = dict(global_neighbors=36, region_neighbors=16, rank=10, clip_floor=.185,
             fg_floor=.105, donor_slack=.09, selectivity_mean=.004,
             selectivity_each=-.004, min_color_pixel_fraction=.07,
             max_pair_overlap=.30, max_per_image=2, reuse_fraction=.04)

def region_stream(enc, paths, boxes, keep_activations=False):
    """Encode the indicated real pixels. Returns one row per box, in input order."""
    batch, parts = [], []
    for path, bb in zip(paths,boxes):
        with Image.open(path) as src:
            im = src.convert("RGB")
        try:
            for b in bb:
                batch.append(im.copy() if tuple(b)==FULL else im.crop(pixelbox(im.size,b)))
                if len(batch)==VIS_BATCH:
                    try:
                        x,m,v=enc.encode_images(batch)
                        parts.append((x,m,v) if keep_activations else (v,))
                    finally:
                        for p in batch: p.close()
                        batch=[]
        finally:
            im.close()
    if batch:
        try:
            x,m,v=enc.encode_images(batch)
            parts.append((x,m,v) if keep_activations else (v,))
        finally:
            for p in batch: p.close()
    return tuple(torch.cat(val,dim=0) for val in zip(*parts))

def write_candidates(ds):
    from .transfer_v2_evidence import accept, prepare_bank
    d = OUT / ds
    inp = read(d / "input.json")
    l, u = inp["l"],inp["u"]
    bank = read(d / "train_phrases.json")["bank"]
    phrases, prompts, specs = prepare_bank(bank)
    assert len(phrases)==len(specs) and len(set(prompts))==len(prompts)
    available = np.array([s["eligible"] for s in specs],dtype=bool)
    pin = np.array([s["prompt"] for s in specs])
    lookup = [set() for _ in l]
    donors = []
    for i,p in enumerate(phrases):
        assert prompts[pin[i]]==p["text"]
        dr = np.array([int(j) for j in p["donors"]],dtype=np.int64)
        assert len(dr) and all(p["donors"][str(j)] in l[j]["text"] for j in dr)
        donors.append(dr)
        if available[i]:
            for j in dr: lookup[j].add(i)
    encs, lt, pt, ref = [], [], [], []
    for name in MODELS_USED:
        check()
        pack=load(PREV/ds/(name+"_train.pt"))
        assert pack["source"]==inp["source"] and pack["l_ids"]==[x["image_id"] for x in l]
        x=pack["vis"][:len(l)].cuda()
        enc=Encoder(name)
        t=enc.texts(prompts).cuda()
        z=(x@t.T).cpu().numpy()
        med=[np.median(z[js,pin[i]]) for i,js in enumerate(donors)]
        encs.append(enc);lt.append(x);pt.append(t);ref.append(np.array(med))
        del pack
    metadata=dict(phrases=len(phrases), eligible=int(available.sum()), prompts=len(prompts), rules=RULES)
    save(d/"matching_protocol.json",metadata)
    ahead = os.environ.get("REGION_PRECOMPUTING") == "1"
    for start,rows,p in region_shards(ds,"train",await_cached=ahead):
        dst=d/"candidates"/f"{start:06}.json"
        q=read(p); ids=q["ids"]; bb=q["boxes"]
        if dst.exists():
            c=read(dst);assert c["ids"]==ids
            continue
        paths=[root(ds)/r["image_path"] for r in rows]
        variants=[[FULL,*bs] for bs in bb]
        offsets=np.cumsum([0]+[len(bs) for bs in variants])
        scores=[]; nns=[]; neighbours=[]
        for enc,x,t in zip(encs,lt,pt):
            check()
            v,=region_stream(enc,paths,variants)
            v=v.cuda()
            scores.append((v@t.T).cpu().numpy())
            n=v@x.T
            nns.append(torch.topk(n,min(len(x),RULES["global_neighbors"]),dim=1,sorted=True).indices.cpu().numpy())
            neighbours.append(n.cpu().numpy())
        scores=np.stack(scores)
        status=Counter()
        candidates=[]
        for j, (startv,stopv) in enumerate(zip(offsets[:-1],offsets[1:])):
            check()
            row=rows[j]
            globals_=set()
            for ns in nns:
                for g in ns[startv]: globals_.update(lookup[g])
            per_image=[]
            colour={}
            for reg,b in enumerate(bb[j],1):
                v=startv+reg
                eg=set(globals_)
                for ns in nns:
                    for nn in ns[v,:RULES["region_neighbors"]]: eg.update(lookup[nn])
                if not eg:
                    status["no_neighbor_phrase"]+=1
                    continue
                tset=np.array(sorted(eg),dtype=np.int64)
                sim=scores[:,v,pin[tset]]
                orders=np.argsort(-sim,axis=1,kind="stable")[:,:RULES["rank"]]
                rank=[{int(tset[q]):i+1 for i,q in enumerate(line)} for line in orders]
                common=sorted(rank[0].keys() & rank[1].keys())
                far=[startv+rr for rr,b2 in enumerate(bb[j],1) if rr!=reg and iou(b,b2)<.30]
                other=np.mean(scores[:,far],axis=1) if far else scores[:,startv]
                for t in common:
                    z=scores[:,v,pin[t]]
                    margins=z-other[:,pin[t]]
                    refline=np.array([r[t] for r in ref])
                    if z[0]<RULES["clip_floor"] or z[1]<RULES["fg_floor"] or (z<refline-RULES["donor_slack"]).any():
                        status["absolute_or_donor"]+=1
                        continue
                    if min(margins)<RULES["selectivity_each"] or margins.mean()<RULES["selectivity_mean"]:
                        status["not_spatially_specific"]+=1
                        continue
                    ok,e=accept(specs[t],scores[:,v])
                    if not ok:
                        status["evidence/"+e["reason"]]+=1
                        continue
                    phrase=phrases[t]
                    col_fraction=None
                    if phrase["kind"]=="color":
                        k=(reg,phrase["text"].split()[0])
                        if k not in colour:colour[k]=color_evidence(paths[j],b,k[1])
                        col_fraction=colour[k]
                        if col_fraction<RULES["min_color_pixel_fraction"]:
                            status["not_enough_color_pixels"]+=1
                            continue
                    js=donors[t]
                    affinity=sum(n[v,js] for n in neighbours)
                    i=int(js[affinity.argmax()])
                    sc=sum(1/(3+r[t]) for r in rank)+margins.sum()+.25*(z-refline).sum()
                    rec=dict(u=start+j, image_id=row["image_id"], box=b, proposal=reg,
                             phrase=phrase["text"], source_span=phrase["donors"][str(i)], donor=i,
                             source_image=l[i]["image_id"],source_caption=l[i]["caption_id"],
                             kind=phrase["kind"], score=z.tolist(), region_advantage=margins.tolist(),
                             color_fraction=col_fraction,evidence=e,priority=float(sc))
                    per_image.append(rec)
                    status["accepted"]+=1
            per_image.sort(key=order)
            candidates.extend(per_image[:16])
        save(dst,dict(ids=ids,counts=dict(status),pairs=candidates))
        print("scored",ds,start+len(rows),"/",len(u),"retained proposals",len(candidates),flush=True)

def order(c):
    return (-c["priority"],c["u"],c["proposal"],c["phrase"])

def select(ds):
    d=OUT/ds
    inp=read(d/"input.json")
    seen, pairs = [], []
    status=Counter()
    for p in sorted((d/"candidates").glob("*.json")):
        c=read(p);seen.extend(c["ids"]);pairs.extend(c["pairs"]);status.update(c["counts"])
    assert seen == [r["image_id"] for r in inp["u"]]
    r=RULES; limit=max(32, math.ceil(len(seen)*r["reuse_fraction"]))
    counts=Counter(); selected=defaultdict(list)
    for c in sorted(pairs,key=order):
        check()
        t=c["phrase"]; ws=set(t.split())
        old=selected[c["u"]]
        if len(old)>=r["max_per_image"] or counts[t]>=limit:
            continue
        if any(iou(c["box"],z["box"])>r["max_pair_overlap"] or ws&set(z["phrase"].split()) for z in old):
            continue
        assert c["source_span"] in inp["l"][c["donor"]]["text"] and c["image_id"]==inp["u"][c["u"]]["image_id"]
        counts[t]+=1
        old.append(c)
    out=[c for j,rr in sorted(selected.items()) for c in rr]
    stats=dict(scanned=len(seen),images=len({c["image_id"] for c in out}),pairs=len(out),
               phrases=len(counts),kinds=dict(Counter(c["kind"] for c in out)),reasons=dict(status),
               phrase_reuse_cap=limit,two_region_images=sum(len(rr)==2 for rr in selected.values()))
    save(d/"mapping.json",dict(source=inp["source"],stats=stats,pairs=out))
    print("selected",ds,{k:v for k,v in stats.items() if k!="reasons"},flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    for ds in sys.argv[1:]:
        check()
        if not (OUT/ds/"mapping.json").exists():
            write_candidates(ds)
            select(ds)

