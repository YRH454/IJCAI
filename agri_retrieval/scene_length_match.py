"""Verified anchor expansions from literal visible captions. Supports a CPU-only queue."""
import argparse,hashlib,itertools,math,os,re,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .scene_length_bank import ATT,TOKEN
from .transfer_data import OUT,MODELS,check,read,root,save
from .transfer_donor_bank import CpuClip,cropped
from .transfer_v2_evidence import _singular

def fingerprint(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class CpuFG:
    def __init__(self):
        from transformers import AutoImageProcessor,AutoTokenizer,AutoModelForCausalLM
        path=str(MODELS/"fgclip2");self.m=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,local_files_only=True).eval().requires_grad_(False)
        self.proc=AutoImageProcessor.from_pretrained(path,local_files_only=True,use_fast=False);self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    @torch.inference_mode()
    def images(self,ims):
        ans=[]
        for i in range(0,len(ims),8):
            check();p=self.proc(images=ims[i:i+8],return_tensors="pt",max_num_patches=256)
            z=self.m.vision_model(pixel_values=p["pixel_values"],attention_mask=p["pixel_attention_mask"],spatial_shapes=p["spatial_shapes"]).pooler_output
            ans.append(torch.nn.functional.normalize(z.float(),dim=-1))
        return torch.cat(ans)
    @torch.inference_mode()
    def texts(self,ts):
        ans=[]
        for i in range(0,len(ts),16):
            check();b=self.tok(ts[i:i+16],return_tensors="pt",padding="max_length",max_length=196,truncation=True)
            z=self.m.longtext_head(self.m.text_model(**b,walk_type="long").pooler_output)
            ans.append(torch.nn.functional.normalize(z.float(),dim=-1))
        return torch.cat(ans)
def key(w):
    return {"men":"man","women":"woman","children":"child","kids":"child","kid":"child","feet":"foot","people":"person",
            "bikes":"bicycle","bike":"bicycle","aircraft":"airplane","planes":"airplane","plane":"airplane"}.get(w,_singular(w))
def unite(bb):
    return tuple(min(b[i] for b in bb) if i<2 else max(b[i] for b in bb) for i in range(4))
def rivals(row,facts):
    # Each addition needs its own visual check; a matching noun cannot license a new verb or color.
    h=row["surface_heads"];s=row["span"].lower();tests=[]
    ix={key(v):i for i,v in enumerate(row["heads"])}
    for color,lemma,head in row["attrs"]:
        tests.append(([ix[key(lemma)]],color+" "+head,[head,*[t+" "+head for t in ATT[color]]]))
    for word,lemma,term in row["compounds"]:
        if term not in facts[ix[key(lemma)]]["phrase"].lower():
            # No rival vocabulary for an unseen compound identity, so abstain.
            return None
    if row["action"]:
        verb,original=row["action"];alts={
          "wear":["holding","carrying"],"hold":["wearing","standing near"],"ride":["standing next to","pushing"],
          "play":["holding","standing next to"],"sit":["standing","walking"],"stand":["sitting","kneeling"],
          "walk":["sitting","running"],"run":["standing","walking"],"jump":["standing","sitting"],
          "swim":["standing","sitting"],"park":["moving","passing"],"fly":["parked","standing still"],
          "cross":["running alongside","stopping before"],"surround":["next to","far from"],
          "intersect":["parallel to","beside"],"carry":["standing next to","pushing"]}
        if verb not in alts:return None
        # Use comparable, grammatical infinitive/participle-independent alternatives.
        subj=h[0];obj=" ".join(h[1:]);foils=[(subj+" "+v+" "+obj).strip() for v in alts[verb]]
        tests.append((list(range(len(h))),s,[" and ".join(h),*foils]))
    if row["prep"]:
        prep=row["prep"];foils={"on":["under","beside"],"in":["outside","beside"],"near":["far from"],
                "beside":["far from"],"under":["above","beside"],"above":["below","beside"],"over":["below","beside"],
                "below":["above","beside"],"behind":["in front of"],"along":["across"],"across":["along"],
                "through":["beside"],"around":["far from"],"with":["far from"],"by":["far from"],"at":["far from"]}
        if prep not in foils or len(h)!=2:return None
        tests.append(([0,1],s,[" and ".join(h)]+[re.sub(r"\b"+prep+r"\b",t,s,count=1) for t in foils[prep]]))
    return tests
def candidates(q,bank,index):
    fs=q["facts"];groups=defaultdict(list)
    for j,f in enumerate(fs):groups[key(f["head"].lower().split()[-1])].append(j)
    ns=set(i for k in groups for i in index.get(k,[]));by={}
    for i in sorted(ns):
        x=bank[i]
        if any(key(w) not in groups for w in x["heads"]):continue
        for refs in itertools.product(*(groups[key(w)] for w in x["heads"])):
            if len(set(refs))!=len(refs):continue
            facts=[fs[j] for j in refs];tests=rivals(x,facts)
            if tests is None:continue
            ident=(x["span"].casefold(),tuple(refs))
            source_match=sum(f["donor"]==x["donor"] for f in facts)
            if ident in by and by[ident]["source_match"]>=source_match:continue
            by[ident]=dict(i=i,refs=refs,tests=[(unite([facts[j]["box"] for j in rr]),p,ff) for rr,p,ff in tests],
                source_match=source_match,quality=sum(f["fg_crop"] for f in facts)/len(facts))
    return list(by.values())
def choose(options,bank,target):
    # Exact search over disjoint anchored regions, pruning only dominated same-length synonyms.
    # Keep some lexical variants per group to preserve donor diversity.
    bucket=defaultdict(list)
    for o in options:
        x=bank[o["i"]];bucket[tuple(sorted(o["refs"])),x["words"]].append(o)
    opts=[c for b in bucket.values() for c in sorted(b,key=lambda c:(-c["quality"],c["i"]))[:4]]
    states=[((),frozenset(),frozenset(),0,0.)]
    best=None
    for c in sorted(opts,key=lambda c:(-len(c["refs"]),-bank[c["i"]]["words"],c["i"])):
        x=bank[c["i"]];new=[]
        for sel,seen,terms,n,quality in states:
            if set(c["refs"])&seen or n+x["words"]>target["hi"]:continue
            st=(sel+(c,),seen.union(c["refs"]),terms.union(x["content"]),n+x["words"],quality+c["quality"])
            new.append(st)
            ns,anchors,distinct,w,confidence=st
            if len(anchors)<2 or w<target["lo"] or len(distinct)<target["content_lo"]:continue
            # Score fidelity to the native median before visual tie-breaks; candidates have already passed gates.
            score=(-abs(w-target["mid"]), min(len(distinct),target["content_mid"]), confidence/len(ns),-len(ns))
            if best is None or score>best[0]:best=score,ns
        states+=new
        if len(states)>900:
            states=sorted(states,key=lambda st:(len(st[1]),-abs(st[3]-target["mid"]),len(st[2]),st[4]),reverse=True)[:899]+[states[0]]
    return best[1] if best else ()
def run(ds):
    check();d=OUT/ds;src=OUT.parent/"scene_set_joint_v1"/ds
    bankfile=d/"bank.json";a=read(bankfile);bank=a["records"];target=a["target"]
    prev=read(src/"verified_sets.json");inp=read(src/"input.json");assert prev["meta"]["source"]==a["source"]==inp["source"]
    assert all(set(q)=={"image_id","image_path"} for q in inp["u"])
    meta=dict(source=inp["source"],bank_sha=fingerprint(bankfile),map_sha=fingerprint(src/"verified_sets.json"),
              code=fingerprint(Path(__file__)),mode="two frozen teachers on each new detail",target=target)
    save(d/"input.json",inp)
    if (d/"verified_sets.json").exists():
        assert read(d/"verified_sets.json")["meta"]==meta;return
    index=defaultdict(list)
    for i,x in enumerate(bank):index[key(x["heads"][0])].append(i)
    pool=[q for q in prev["rows"] if q["eligible"]]
    pending=[];need=set()
    for q in pool:
        opts=candidates(q,bank,index)
        if not choose(opts,bank,target):continue
        pending.append((q,opts))
        for c in opts:
            for _,p,ff in c["tests"]:need.update([p,*ff])
    save(d/"proposal_count.json",dict(source=inp["source"],target=target,scanned=len(inp["u"]),anchored=len(pool),
        possible=len(pending),prompts=len(need),before_visual_verification=True))
    print(ds,"can reach both length and lexical target before new visual checks",len(pending),"/",len(pool),flush=True)
    rows=[]; models=None; mats=None;lookup={s:i for i,s in enumerate(sorted(need))}
    for n in range(0,len(pending),24):
        check();sub=pending[n:n+24];dst=d/"checked"/f"{n:06d}.json"
        if dst.exists():
            part=read(dst);assert part["meta"]==meta and part["ids"]==[q["image_id"] for q,_ in sub]
        else:
            batch=[]
            for q,opts in sub:
                fs=q["facts"];boxes=sorted({b for c in opts for b,_,_ in c["tests"]});zs=[]
                if boxes:
                    if models is None:
                        models=[CpuClip(),CpuFG()];mats=[m.texts(sorted(need)).T.contiguous() for m in models]
                    with Image.open(root(ds)/inp["u"][q["u"]]["image_path"]) as im:rgb=im.convert("RGB")
                    ims=[cropped(rgb,b) for b in boxes];rgb.close()
                    try:zs=[(m.images(ims)@t).numpy() for m,t in zip(models,mats)]
                    finally:
                        for im in ims:im.close()
                ok=[]
                for c in opts:
                    proof=[];valid=True
                    for b,p,ff in c["tests"]:
                        ix=boxes.index(b);scores=[float(z[ix,lookup[p]]) for z in zs]
                        margins=[s-max(float(z[ix,lookup[f]]) for f in ff) for z,s in zip(zs,scores)]
                        if scores[0]<.185 or scores[1]<.105 or min(margins)<.001 or sum(margins)/2<.004:
                            valid=False;break
                        proof.append(dict(box=list(b),claim=p,alternatives=ff,scores=scores,margins=margins))
                    if valid:ok.append({**c,"proof":proof})
                picked=choose(ok,bank,target)
                if not picked:continue
                fsout=[]; allterms=set()
                for c in picked:
                    x=bank[c["i"]];anchors=[fs[j] for j in c["refs"]];don=inp["l"][x["donor"]]
                    assert don["text"][x["start"]:x["end"]]==x["span"]
                    allterms.update(x["content"])
                    fsout.append(dict(phrase=x["span"].casefold(),source_span=x["span"],source_image=x["source_image"],
                       source_caption=x["source_caption"],donor=x["donor"],start=x["start"],end=x["end"],head=x["heads"][0],
                       box=list(unite([f["box"] for f in anchors])),anchors=anchors,extra_checks=c["proof"],content=x["content"]))
                # Punctuation only: adjacent spans do not imply a shared agent or a new interaction.
                cap="; ".join(f["source_span"] for f in fsout)+"."
                nw=len(TOKEN.findall(cap));content=sum(len(f["content"]) for f in fsout)
                assert target["lo"]<=nw<=target["hi"] and len(allterms)>=target["content_lo"]
                batch.append(dict(eligible=True,u=q["u"],image_id=q["image_id"],caption=cap,words=nw,content_words=content,
                                 distinct_content=len(allterms),facts=fsout))
            part=dict(meta=meta,ids=[q["image_id"] for q,_ in sub],rows=batch);save(dst,part)
        rows.extend(part["rows"]);print("expanded",ds,min(n+24,len(pending)),"/",len(pending),"eligible",len(rows),flush=True)
    s=dict(scanned=len(inp["u"]),base_eligible=len(pool),before_extra_checks=len(pending),scene_count=len(rows),
        three_plus=sum(len(q["facts"])>=3 for q in rows),distinct_captions=len({q["caption"].casefold() for q in rows}),
        mean_words=float(np.mean([q["words"] for q in rows])) if rows else None,
        mean_content=float(np.mean([q["content_words"] for q in rows])) if rows else None,
        quartiles=np.percentile([q["words"] for q in rows],[25,50,75]).tolist() if rows else None,
        words_hist=dict(Counter(q["words"] for q in rows)),whole_donor=sum(len(q["facts"])==1 for q in rows),
        multi_donor=sum(len({f["donor"] for f in q["facts"]})>1 for q in rows))
    save(d/"verified_sets.json",dict(meta=meta,stats=s,rows=rows));print("complete",ds,s,flush=True)
if __name__=="__main__":
    torch.set_num_threads(3);run(sys.argv[1])
