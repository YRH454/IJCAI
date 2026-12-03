"""Independent FG-CLIP2 target and scene checks before any SigLIP2 optimization."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .transfer_data import OUT,check,read,save,root
from .transfer_encode import Encoder
from .transfer_v2_match import FULL,region_stream
from .transfer_donor_bank import overlap_fraction
from .scene_set_map import ELEMENT,construct,footprint,refs,passes,family,signature

ALIASES={k:v for v,ks in {
    "child":["child","children","kid","baby","toddler","boy","girl"],
    "person":["person","people","man","men","woman","women","adult","guy","lady","ladies"],
    "bicycle":["bicycle","bike"],"cyclist":["bicycler","cyclist","bicyclist"],
    "car":["automobile","car"],"aircraft":["plane","airplane","aircraft"],
    "road":["street","road"],"house":["home","house"],"ship":["vessel","ship"],
    "field":["farmland","cropland"],"tree":["woodland","forest"],
    "grass":["grassland","meadow"],"sea":["ocean","sea"],
    "hand":["hand","finger"],"foot":["foot","feet","toe"],
}.items() for k in ks}
def semkey(v):return ALIASES.get(family(v),family(v))
class FG(Encoder):
    @torch.inference_mode()
    def encode_images(self,ims):
        check()
        b=self.proc(images=ims,return_tensors="pt",max_num_patches=256)
        pooled=self.vis(pixel_values=b["pixel_values"].cuda().half(),
            attention_mask=b["pixel_attention_mask"].cuda(),spatial_shapes=b["spatial_shapes"].cuda()).pooler_output
        return None,None,F.normalize(pooled.float(),dim=-1).cpu()
def verify(ds,inp):
    d=OUT/ds; path=d/"verified_sets.json";raw=read(d/"scene_sets.json")
    meta=dict(**raw["meta"],verification_code=signature(Path(__file__)),shortlist_sha256=signature(d/"scene_sets.json"))
    if path.exists():
        result=read(path);assert result["meta"]==meta;return result
    vocab=read(ELEMENT/ds/"elements.json")["vocab"]
    names,ix,comp=refs(vocab);at={v["phrase"]:i for i,v in enumerate(vocab)};tv=None;enc=None
    res=[];reasons=Counter()
    for a in range(0,len(raw["rows"]),64):
        check();rs=raw["rows"][a:a+64]; dst=d/"verified"/f"{a:06d}.json"
        if dst.exists():
            chunk=read(dst);assert chunk["meta"]==meta and [r["image_id"] for r in chunk["rows"]]==[r["image_id"] for r in rs]
        else:
            if enc is None:enc=FG("fgclip2");tv=enc.texts(names).cuda()
            counts=Counter();rows=[]
            for b0 in range(0,len(rs),12):
                sub=rs[b0:b0+12];bb=[[FULL,*[p["box"] for p in q["facts"]]] for q in sub]
                vec,=region_stream(enc,[root(ds)/inp["u"][q["u"]]["image_path"] for q in sub],bb)
                zz=(vec.cuda()@tv.T).cpu().numpy();off=0
                for q,boxes in zip(sub,bb):
                    z=zz[off:off+len(boxes)];off+=len(boxes);cc=[]
                    for k,old in enumerate(q["facts"],1):
                        t=at[old["phrase"]];sc=float(z[k,ix[t]])
                        others=[j for j in range(1,len(boxes)) if j!=k and overlap_fraction(boxes[k],boxes[j])<=.20]
                        ref=float(z[others,ix[t]].mean()) if others else float(z[0,ix[t]])
                        rank=1+int((z[k,ix]>sc).sum())
                        grank=1+int((z[0,ix]>z[0,ix[t]]).sum())
                        if sc<.105 or rank>min(16,math.ceil(.05*len(vocab))):counts["weak_independent_crop"]+=1;continue
                        if sc-ref<.005:counts["no_independent_local_margin"]+=1;continue
                        if not passes(z[k],sc,comp[t]):counts["confusable_modifier_or_rival"]+=1;continue
                        cc.append(dict(**old,fg_crop=sc,fg_local_margin=sc-ref,fg_rank=rank,fg_global_rank=grank,
                            whole_anchor=grank<=min(32,math.ceil(.10*len(vocab))) and float(z[0,ix[t]])>=.095))
                    seen=set();unique=[]
                    for c in sorted(cc,key=lambda c:(not c["whole_anchor"],c["fg_rank"],-c["strength"],c["phrase"])):
                        h=semkey(c["head"])
                        if h in seen:counts["alias"]+=1;continue
                        seen.add(h);unique.append(dict(**c,_mask=footprint(c["box"])))
                    result=construct(unique)
                    # Retain zero/singleton counts even if no scene can be trained.
                    if len(result["facts"])>=2 and not any(c["whole_anchor"] for c in result["facts"]):
                        counts["multi_without_scene_anchor"]+=1
                    result["eligible"]=len(result["facts"])>=2 and any(c["whole_anchor"] for c in result["facts"])
                    rows.append(dict(u=q["u"],image_id=q["image_id"],**result))
            chunk=dict(meta=meta,rows=rows,rejections=dict(counts));save(dst,chunk)
        res.extend(chunk["rows"]);reasons.update(chunk["rejections"])
        if a%256==0 or a+64>=len(raw["rows"]):
            print("FG verified",ds,len(res),"/",len(raw["rows"]),"eligible sets",sum(q["eligible"] for q in res),flush=True)
    kept=[q for q in res if q["eligible"]];hist=Counter(len(q["facts"]) for q in res)
    used=[p for q in kept for p in q["facts"]];stats=dict(scanned=len(res),scene_count=len(kept),
        three_plus=sum(len(q["facts"])>=3 for q in kept),training_facts=len(used),fact_count_distribution=dict(sorted(hist.items())),
        no_whole_anchor=reasons["multi_without_scene_anchor"],types=len({p["phrase"] for p in used}),
        training_donors=len({p["donor"] for p in used}),training_kinds=dict(Counter(p["kind"] for p in used)),
        multiple_donor_sets=sum(len({p["donor"] for p in q["facts"]})>1 for q in kept),rejections=dict(reasons))
    result=dict(meta=meta,raw_stats=raw["stats"],stats=stats,rows=res)
    save(path,result);print("FG result",ds,stats,flush=True);return result
