"""Match a full visible-L element bank to held-out-caption train images; no U text or dev."""
from collections import Counter, defaultdict
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
import torch
from .transfer_data import OUT, check, load, read, root, save, tensor_save
from .transfer_encode import Encoder
from .transfer_match import color_evidence, iou
from .transfer_v2_match import FULL, region_stream
from .transfer_v2_evidence import _parent_texts, _rivals_for, _singular, COLORS
from .transfer_donor_bank import overlap_fraction, SPECIAL_RIVALS

V2=Path(os.environ["REGION_V2"])
ELEMENT=V2.parent/"whole_image_evidence"
# Center and corner windows for L; real DINO proposals plus four tiles for U.
TILES=[[0,0,.53,.53],[.47,0,1,.53],[0,.47,.53,1],[.47,.47,1,1]]
DB=[list(FULL),*TILES,[.24,.18,.76,.82],[0,.24,.53,.77],[.47,.24,1,.77]]
BLOCK=set("air anger attention fun occasion location area areas distance excitement motion time side sides variation lifestyle intent direction directions daylight type types landscape scenery view image images size sizes kind kinds places someone something activity activities number numbers corner corners top bottom surface surfaces proximity parts shape shapes atmosphere position positions midst lot lots majority background foreground pattern patterns photo photograph aerial satellite middle left right center centre use usage order fashion situation scene scenes part manner piece pieces appearance variety anything purpose end ends edge edges".split())
def signature(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def family(t):return _singular(t.split()[-1])
def words(t):return {_singular(x) for x in t.split() if x not in COLORS|{"a","an","in","of","the","on","with","at"}}
def footprint(b):
    g=(np.arange(24)+.5)/24
    return ((g>=b[0])&(g<b[2]))[None,:]&((g>=b[1])&(g<b[3]))[:,None]
def refs(vocab):
    names={x["phrase"] for x in vocab}; extra=[]
    act=defaultdict(list)
    for v in vocab:
        if v["kind"]=="activity":act[v["head"]].append(v["phrase"])
    for v in vocab:
        t,h,k=v["phrase"],v["head"],v["kind"]
        rivals=set(_rivals_for(t,h,k,act))|set(SPECIAL_RIVALS.get(t,()))
        parents=set(_parent_texts(t,h,k))-{t}
        extra.append((sorted(parents),sorted(rivals)))
        names.update(parents|rivals)
    names=sorted(names); idx={s:i for i,s in enumerate(names)}
    return names, np.array([idx[v["phrase"]] for v in vocab]), [([idx[s] for s in a],[idx[s] for s in b]) for a,b in extra]
def passes(z,score,comparisons):
    pa,ri=comparisons
    return (not pa or score>=z[pa].max()+.004) and (not ri or score>=z[ri].max()+.004)
def donor_bank(ds,enc,l,vocab,tv,ix,comp,meta):
    path=OUT/ds/"scene_donors.pt"
    if path.exists():
        old=load(path);assert old["meta"]==meta
        return old["entries"]
    ref=defaultdict(list)
    for t,v in enumerate(vocab):
        for j,s in v["donors"].items():
            assert s in l[int(j)]["text"] and s.casefold()==v["phrase"]
            ref[int(j)].append((t,s))
    far={i:[k for k in range(1,len(DB)) if k!=i and overlap_fraction(DB[i],DB[k])<=.16] for i in range(1,len(DB))}
    entries=defaultdict(list)
    for a in range(0,len(l),24):
        check(); chunk=l[a:a+24]
        f,=region_stream(enc,[root(ds)/q["image_path"] for q in chunk],[DB]*len(chunk))
        ff=f.reshape(len(chunk),len(DB),-1)
        zz=(f.cuda()@tv.T).cpu().numpy().reshape(len(chunk),len(DB),-1)
        for j,(z,fj) in enumerate(zip(zz,ff),a):
            for t,lit in ref[j]:
                s=z[:,ix[t]];v=vocab[t]
                for k_ in np.argsort(-s[1:],kind="stable"):
                    k=int(k_)+1;neg=far[k]
                    if not neg:continue
                    margin=float(s[k]-s[neg].max())
                    if s[k]<max(.185,s[0]-.03) or margin<.008 or not passes(z[k],s[k],comp[t]):continue
                    if v["kind"]=="color" and color_evidence(root(ds)/l[j]["image_path"],DB[k],v["phrase"].split()[0])<.07:continue
                    entries[t].append(dict(donor=j,span=lit,k=k,neg=neg,pos=fj[k].clone(),other=fj[neg].clone(),score=float(s[k]),margin=margin))
                    break
    packed=dict(entries);tensor_save(path,dict(meta=meta,entries=packed))
    return packed
def construct(cc):
    used=np.zeros((24,24),bool);keep=[];tokens=set();cc=list(cc)
    while cc:
        def value(q):
            return q["strength"]+.11*(q["_mask"]&~used).mean()-.045*max((iou(q["box"],p["box"]) for p in keep),default=0.)
        i=max(range(len(cc)),key=lambda i:value(cc[i]));q=cc.pop(i)
        if words(q["phrase"])&tokens or any(iou(q["box"],p["box"])>.48 for p in keep):continue
        novel=q["_mask"]&~used
        if keep and novel.sum()<.16*q["_mask"].sum():continue
        used|=q["_mask"];tokens.update(words(q["phrase"]));keep.append(q)
    for q in keep:q.pop("_mask")
    order=sorted(keep,key=lambda q:q["phrase"])
    phrases=[q["phrase"] for q in order]
    links=[]
    for i,q in enumerate(order):
        for p in order[i+1:]:
            a,b=q["box"],p["box"]
            for axis,name in ((0,"left of"),(1,"above")):
                if a[axis+2]+.08<b[axis]:links.append([q["phrase"],name,p["phrase"]]);break
                if b[axis+2]+.08<a[axis]:links.append([p["phrase"],name,q["phrase"]]);break
    # Classifier-predicted box layout is logged separately. Avoid asserting relations
    # such as holding or riding between two independently matched elements.
    caption="Visible details: "+"; ".join(phrases)+"." if phrases else ""
    return dict(facts=keep,caption=caption,box_layout=links,box_union=float(used.mean()))
def match(ds):
    d=OUT/ds; check()
    inp=read(V2/ds/"input.json");bankpath=ELEMENT/ds/"elements.json";bank=read(bankpath)
    l,u=inp["l"],inp["u"]; assert all(set(q)=={"image_id","image_path"} for q in u)
    assert not {q["image_id"] for q in l}&{q["image_id"] for q in u} and bank["labels_scanned"]==len(l)
    meta=dict(source=inp["source"],bank_sha256=signature(bankpath),algorithm_sha256=signature(Path(__file__)))
    save(d/"input.json",inp)
    if (d/"scene_sets.json").exists():
        assert read(d/"scene_sets.json")["meta"]==meta
        return
    vocab=[v for v in bank["vocab"] if not (set(v["head"].split())&BLOCK) and
           (v["kind"]!="color" or v["phrase"].split()[0] in COLORS)]
    names,ix,comp=refs(vocab)
    enc=Encoder("clip"); tv=enc.texts(names).cuda()
    entries=donor_bank(ds,enc,l,vocab,tv,ix,comp,meta)
    eligible=np.array(sorted(entries)); assert len(eligible)>=10
    print("donor bank",ds,len(eligible),"/",len(vocab),"types with visual evidence",flush=True)
    # CPU feature comparisons use small numpy arrays. Organize each term's possible
    # donor locations once, then select the best compatible donor for each crop.
    pos={t:torch.stack([q["pos"] for q in aa]).numpy() for t,aa in entries.items()}
    neg={t:[q["other"].numpy() for q in aa] for t,aa in entries.items()}
    rows=[]
    for p in sorted((V2/ds/"train_regions").glob("*.json")):
        check();part=read(p); start=len(rows); nr=len(part["ids"]); us=u[start:start+nr]
        assert part["ids"]==[q["image_id"] for q in us]
        dest=d/"sets"/p.name
        if dest.exists():
            old=read(dest);assert old["meta"]==meta and [r["image_id"] for r in old["rows"]]==part["ids"]
            rows.extend(old["rows"]);continue
        chunk=[]
        for b0 in range(0,nr,12):
            check()
            sub=us[b0:b0+12];boxes=[]
            for proposed in part["boxes"][b0:b0+12]:
                bs=list(proposed)
                bs.extend(q for q in TILES if all(iou(q,o)<.80 for o in proposed))
                boxes.append([FULL,*bs])
            vv,=region_stream(enc,[root(ds)/q["image_path"] for q in sub],boxes)
            zs=(vv.cuda()@tv.T).cpu().numpy();vs=vv.numpy();cur=0
            for j,(r,bb) in enumerate(zip(sub,boxes)):
                z=zs[cur:cur+len(bb)];f=vs[cur:cur+len(bb)];cur+=len(bb); cc=[]
                for k in range(1,len(bb)):
                    b=bb[k];far=[j for j in range(1,len(bb)) if j!=k and overlap_fraction(b,bb[j])<=.16]
                    if not far:continue
                    sc=z[k,ix[eligible]]
                    mg=sc-z[far][:,ix[eligible]].mean(0)
                    rank=sc+.30*mg+.10*z[0,ix[eligible]]
                    for e in np.argsort(-rank,kind="stable")[:6]:
                        t=int(eligible[e]);v=vocab[t]
                        if sc[e]<.204 or mg[e]<.012 or not passes(z[k],sc[e],comp[t]):continue
                        if v["kind"]=="color" and color_evidence(root(ds)/r["image_path"],b,v["phrase"].split()[0])<.07:continue
                        cos=pos[t]@f[k]
                        best=None
                        for h in np.argsort(-cos,kind="stable"):
                            a=entries[t][h];c=float(cos[h])
                            if c<.48:break
                            gap=c-float((neg[t][h]@f[k]).max())
                            if gap<.015 or sc[e]<a["score"]-.075:continue
                            score=float(rank[e]+.12*c+.25*min(.15,gap))
                            if best is None or score>best[0]:best=(score,a,c,gap)
                        if best is None:continue
                        score,a,c,gap=best;don=l[a["donor"]]
                        cc.append(dict(phrase=v["phrase"],kind=v["kind"],head=v["head"],box=list(b),_mask=footprint(b),
                            strength=score,target_text=float(sc[e]),target_margin=float(mg[e]),donor_cos=c,donor_gap=gap,
                            source_span=a["span"],donor=a["donor"],source_image=don["image_id"],source_caption=don["caption_id"],
                            donor_box=DB[a["k"]],donor_text=a["score"],donor_margin=a["margin"]))
                chunk.append(dict(u=start+b0+j,image_id=r["image_id"],**construct(cc)))
        save(dest,dict(meta=meta,rows=chunk));rows.extend(chunk)
        print("scanned",ds,len(rows),"/",len(u),"multi-fact so far",sum(len(q["facts"])>=2 for q in rows),flush=True)
    assert [q["image_id"] for q in rows]==[q["image_id"] for q in u]
    hist=Counter(len(q["facts"]) for q in rows)
    stats=dict(scanned=len(u),labels_scanned=len(l),bank_types=len(bank["vocab"]),eligible_types=len(vocab),
               grounded_types=len(entries),scene_count=sum(v for n,v in hist.items() if n>=2),
               three_plus=sum(v for n,v in hist.items() if n>=3),fact_count_distribution=dict(sorted(hist.items())),
               average_box_union_multi=float(np.mean([q["box_union"] for q in rows if len(q["facts"])>=2])) if any(n>=2 for n in hist) else None,
               accepted_donors=len({a["donor"] for q in rows for a in q["facts"]}))
    save(d/"scene_sets.json",dict(meta=meta,stats=stats,rows=rows));print(ds,stats,flush=True)
if __name__=="__main__":
    torch.set_num_threads(2)
    match(sys.argv[1])
