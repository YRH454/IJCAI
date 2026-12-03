"""Match real crops to verbatim noun phrases from visible captions, not U originals."""
import sys
from collections import Counter
import numpy as np
from .transfer_data import *

RULES=dict(global_neighbors=40,region_neighbors=12,clip_floor=.19,fg_floor=.12,
           donor_slack=.085,min_peak=.006,max_reuse=32,max_per_image=2,top_each=8,
           modifier_gain=.005,min_color_pixel_fraction=.06)
def color_evidence(im_path,b,color):
    from PIL import Image
    with Image.open(im_path) as im:
        box=BOX[b] if isinstance(b,(int,np.integer)) else b
        crop=im.crop(pixelbox(im.size,box)).convert("RGB").resize((64,64))
    x=np.asarray(crop.convert("HSV"),dtype=np.float32)/255.;h,s,v=x.transpose(2,0,1);h=h*360
    masks={"black":v<.24,"white":(s<.20)&(v>.78),"grey":(s<.2)&(v>.22)&(v<.81),
           "red":((h<16)|(h>344))&(s>.35)&(v>.26),"green":(h>=60)&(h<=170)&(s>.23)&(v>.18),
           "blue":(h>=175)&(h<260)&(s>.26)&(v>.23),"yellow":(h>=40)&(h<69)&(s>.35)&(v>.48),
           "orange":(h>=12)&(h<45)&(s>.46)&(v>.56),"pink":(h>300)&(s>.18)&(v>.62),
           "purple":(h>=252)&(h<=326)&(s>.23)&(v>.20),"brown":(h<55)&(s>.30)&(v>.15)&(v<.65)}
    return float(masks["grey" if color=="gray" else color].mean())
def iou(a,b):
    dx=max(0,min(a[2],b[2])-max(a[0],b[0]));dy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda t:(t[2]-t[0])*(t[3]-t[1])
    return dx*dy/(area(a)+area(b)-dx*dy+1e-10)
def match(ds):
    check();d=OUT/ds;inp=read(d/"input.json");l,u=inp["l"],inp["u"]
    parsed=read(d/"train_phrases.json");assert parsed["ids"]==[r["caption_id"] for r in l]
    phr=parsed["bank"];heads={r["text"]:j for j,r in enumerate(phr) if r["kind"]=="object"}
    donors=[np.array([int(i) for i in p["donors"]]) for p in phr]; maps=[[] for r in l]
    for t,idx in enumerate(donors):
        for i in idx:maps[i].append(t)
    score=[];bankref=[];near=[]
    for name in MODELS_USED:
        p=load(d/(name+"_train.pt"));assert p["source"]==inp["source"] and p["u_ids"]==[r["image_id"] for r in u]
        lv=p["vis"][:len(l)]; vv=p["vis"][len(l):].reshape(len(u),len(BOX),-1)
        from .transfer_encode import Encoder
        enc=Encoder(name);txt=enc.texts([v["text"] for v in phr]);del enc;torch.cuda.empty_cache()
        tensor_save(d/(name+"_phrases.pt"),dict(texts=[v["text"] for v in phr],vectors=txt))
        score.append((vv@txt.T).numpy()); near.append((vv@lv.T).numpy())
        v=(lv@txt.T).numpy();bankref.append(np.array([np.median(v[ids,k]) for k,ids in enumerate(donors)]))
        del p
    candidates=[]; r=RULES
    for i,row in enumerate(u):
        for b in range(1,len(BOX)):
            eligible=set()
            for nn in near:
                for region,kk in [(0,r["global_neighbors"]),(b,r["region_neighbors"])]:
                    for j in np.argsort(-nn[i,region],kind="stable")[:kk]:eligible.update(maps[j])
            elig=np.array(sorted(eligible)); assert len(elig)>0
            order=[np.argsort(-s[i,b,elig],kind="stable") for s in score]
            ranks=[{int(elig[q]):k+1 for k,q in enumerate(z[:r["top_each"]])} for z in order]
            others=[q for q in range(1,len(BOX)) if q!=b and iou(BOX[q],BOX[b])<.20]
            # The center crop overlaps all four corners. Use its four surrounding
            # views instead of treating an empty comparison as a positive score.
            if not others:others=[q for q in range(1,len(BOX)) if q!=b]
            for t in ranks[0].keys()&ranks[1].keys():
                val=[float(s[i,b,t]) for s in score];peak=[val[j]-float(score[j][i,others,t].mean()) for j in range(2)]
                if (val[0]<r["clip_floor"] or val[1]<r["fg_floor"] or
                    any(val[j]<bankref[j][t]-r["donor_slack"] for j in range(2)) or min(peak)<0 or np.mean(peak)<r["min_peak"]):continue
                phrase=phr[t];gain=None;color_fraction=None
                if phrase["kind"]!="object":
                    bare=heads[phrase["head"]];gain=[val[j]-float(score[j][i,b,bare]) for j in range(2)]
                    if min(gain)<r["modifier_gain"]:continue
                    if phrase["kind"]=="color":
                        color_fraction=color_evidence(root(ds)/row["image_path"],b,phrase["text"].split()[0])
                        if color_fraction<r["min_color_pixel_fraction"]:continue
                # Prefer cross-encoder rank agreement, region selectivity and donor-calibrated scores.
                quality=sum(1/(3+rk[t]) for rk in ranks)+sum(peak)+.25*sum(val[j]-bankref[j][t] for j in range(2))
                idx=donors[t];aff=np.mean([n[i,b,idx] for n in near],axis=0);j=int(idx[aff.argmax()])
                candidates.append(dict(u=i,box=b,t=t,donor=j,kind=phrase["kind"],modifier_gain=gain,
                                       color_fraction=color_fraction,rank=[z[t] for z in ranks],score=val,peak=peak,priority=float(quality)))
    selected={};counts=Counter()
    for c in sorted(candidates,key=lambda c:(-c["priority"],c["u"],c["box"],c["t"])):
        t=c["t"];p=phr[t];i=c["u"];seen=selected.get(i,[]);ws=set(p["text"].split())
        if len(seen)>=r["max_per_image"] or counts[t]>=r["max_reuse"]:continue
        if any(iou(BOX[c["box"]],BOX[x["box"]])>.30 or ws&set(phr[x["t"]]["text"].split()) for x in seen):continue
        j=c["donor"];span=p["donors"][str(j)]
        assert span in l[j]["text"] and u[i]["image_id"]!=l[j]["image_id"]
        c.update(image_id=u[i]["image_id"],bbox_frac=BOX[c["box"]],phrase=p["text"],source_span=span,
                 source_image=l[j]["image_id"],source_caption=l[j]["caption_id"])
        selected.setdefault(i,[]).append(c);counts[t]+=1
    pairs=[c for i,rr in sorted(selected.items()) for c in rr]
    stats=dict(images=len(selected),pairs=len(pairs),phrases=len(counts),sampled_u=len(u),available_u=inp["total_u"],
               two_region_images=sum(len(v)==2 for v in selected.values()),source=inp["source"],rules=r)
    stats["kinds"]=dict(Counter(c["kind"] for c in pairs))
    save(d/"mapping.json",dict(stats=stats,pairs=pairs));print(ds,{k:v for k,v in stats.items() if k not in ("source","rules")},flush=True)
if __name__=="__main__":
    torch.set_num_threads(4)
    for ds in sys.argv[1:]:match(ds)
