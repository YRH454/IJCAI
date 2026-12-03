"""Scoped public training manifests, caption span bank and deadline-aware jobs."""
from pathlib import Path
import argparse, datetime as dt, hashlib, json, os, re, sys
import torch

OUT=Path(os.environ["REGION_RUN"]).resolve()
SUITE=Path(os.environ["RETRIEVAL_BENCH_DIR"]).resolve()
MODELS=Path(os.environ["REGION_MODELS"]).resolve()
DEADLINE=dt.datetime.fromisoformat(os.environ["REGION_DEADLINE"])
if DEADLINE.tzinfo is None: raise ValueError("Deadline must include its time zone")
N=512
DATASETS=("flickr30k","rsitmd","rsicd")
MODELS_USED=("clip","fgclip2")
BOX=((0,0,1,1),(0,0,.58,.58),(.42,0,1,.58),(0,.42,.58,1),(.42,.42,1,1),(.20,.20,.80,.80))
def remaining():
    return (DEADLINE-dt.datetime.now(dt.timezone.utc)).total_seconds()
def check():
    if remaining()<=0: raise TimeoutError("User's local-time deadline reached")
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,x):
    check();p.parent.mkdir(exist_ok=True,parents=True);temp=p.with_suffix(p.suffix+".partial")
    temp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding="utf8");temp.replace(p)
def tensor_save(p,x):
    check();temp=p.with_suffix(p.suffix+".partial")
    with temp.open("wb") as f:torch.save(x,f)
    temp.replace(p)
def load(p):return torch.load(p,weights_only=True,map_location="cpu",mmap=True)
def root(ds):return ((SUITE.parent/"external_rsitmd") if ds=="rsitmd" else SUITE/ds)/"prepared"
def manifests(ds,split):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
    from external_data import load_external_manifests
    return load_external_manifests(root(ds),split=split)
def pixelbox(size,box):
    w,h=size
    return tuple(round(x*v) for x,v in zip(box,(w,h,w,h)))
BLOCK=set("side sides part parts image picture photo photograph photos background foreground middle center centre left right top bottom corner area areas scene view lot number group groups bunch kind type pair one two many several something someone nothing thing things front back distance line rows row variety variety surface edge others look looking way end both piece pieces sort position time variety section body majority series shape place".split())
def bank(rows):
    from nltk.tag import PerceptronTagger
    tag=PerceptronTagger(load=False); lang=OUT/"language"
    field=lambda k:read(lang/("averaged_perceptron_tagger_eng."+k+".json"))
    tag.model.weights=field("weights");tag.tagdict=field("tagdict")
    tag.classes=set(field("classes"));tag.model.classes=tag.classes
    d={}
    for i,r in enumerate(rows):
        for sent in re.split(r"[.;!?]",r["text"]):
            if re.search(r"\b(no|not|without|never)\b",sent,re.I):continue
            toks=list(re.finditer(r"[A-Za-z]+(?:-[A-Za-z]+)*|\d+|[^\w\s]",sent))
            tt=tag.tag([z.group() for z in toks]); j=0
            while j<len(tt):
                k=j
                while k<len(tt) and tt[k][1] in ("JJ","JJR","JJS","NN","NNS","NNP","NNPS"):k+=1
                if k>j and k-j<=5 and tt[k-1][1].startswith("NN"):
                    t=sent[toks[j].start():toks[k-1].end()].strip(); key=t.casefold()
                    if (len(key)>=3 and not set(key.split())&BLOCK and all(re.fullmatch(r"[a-z]+(?:-[a-z]+)*",x) for x in key.split())):
                        d.setdefault(key,{}).setdefault(str(i),t)
                j=max(k,j+1)
    return [{"text":k,"donors":v} for k,v in sorted(d.items())]
def setup():
    check()
    for ds in DATASETS:
        m=manifests(ds,"train"); path=OUT/ds/"input.json"
        ranked=sorted(m["u"],key=lambda r:digest("region-first-v1|"+r["image_id"]))[:N]
        inputs=dict(ds=ds,l=m["l"],u=ranked,bank=bank(m["l"]),source=m["manifest_sha256"],
                    total_u=len(m["u"]),boxes=BOX)
        if path.exists():assert read(path)["source"]==inputs["source"]
        else:save(path,inputs)
        print(ds,len(m["l"]),len(ranked),len(inputs["bank"]),flush=True)
if __name__=="__main__":setup()
