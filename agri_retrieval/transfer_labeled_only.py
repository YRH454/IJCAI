"""Run the matched SigLIP 2 labeled-only training and the shared validation scorer."""
import hashlib
import json
import math
from pathlib import Path
import os
import sys
import torch

from .transfer_data import OUT, check, read, root, save, tensor_save
from .transfer_fit import symmetric
from .transfer_v2_fit import orders,L_BATCH,SEED
from .transfer_v2_match import FULL,region_stream
from .transfer_v2_siglip import encoder_for
from .transfer_v3_fit import copy_validation_regions

V2=Path(os.environ["REGION_V2"]).resolve()
V3=Path(os.environ["REGION_V3"]).resolve()
NAME="siglip2"

def protocol(ds):
    l2=read(V2/ds/"input.json")
    l3=read(V3/ds/"input.json")
    a=read(V2/ds/"siglip2_fit.json")
    b=read(V3/ds/"siglip2_fit.json")
    assert all(a[k]==b[k] for k in ("ds","model","steps","seed","labels","train_manifest","trainable"))
    assert a["ds"]==ds and a["model"]==NAME and a["seed"]==SEED
    assert a["first_region_grad"]>0 and b["first_region_grad"]>0
    assert l2["l"]==l3["l"] and l2["source"]==l3["source"]==a["train_manifest"]
    rows=l2["l"]
    assert len(rows)==a["labels"] and len({r["image_id"] for r in rows})==len(rows)
    # The run's train input contains only visible pairs. No U IDs or texts
    # are ever passed to the trainer or the image stream.
    inp=dict(l=rows,u=[],source=l2["source"])
    proof=hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode("utf8")).hexdigest()
    return inp,a,proof

def fit(ds, *, training_protocol=protocol, seed=SEED):
    check()
    assert OUT!=V2 and OUT!=V3
    d=OUT/ds
    fn=d/(NAME+"_fit")
    if fn.with_suffix(".json").exists() and fn.with_suffix(".pt").exists():
        assert read(fn.with_suffix(".json"))["seed"]==seed
        return
    inp,a,manifest_hash=training_protocol(ds)
    rows=inp["l"]
    save(d/"input.json",inp)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    enc=encoder_for(NAME)
    x,mask,_=region_stream(enc,[root(ds)/r["image_path"] for r in rows],[[FULL] for _ in rows],keep_activations=True)
    text=enc.texts([r["text"] for r in rows]).cuda()
    grouped=[r["text"].casefold().strip() for r in rows]
    index={t:i for i,t in enumerate(sorted(set(grouped)))}
    labels=torch.tensor([index[t] for t in grouped],device="cuda")
    enc.enable_training()
    tail=list(enc.block.mlp.parameters())
    head=list(enc.head.parameters())
    trainable=[k for k,p in enc.model.named_parameters() if p.requires_grad]
    assert trainable==a["trainable"]
    assert {id(p) for p in tail+head}=={id(p) for p in enc.model.parameters() if p.requires_grad}
    original=[p.detach().cpu().clone() for p in tail]
    opt=torch.optim.AdamW([{"params":tail,"lr":4e-6},{"params":head,"lr":1e-5}],weight_decay=.01)
    temp=float(enc.model.logit_scale.exp().clamp(max=100))
    ls=orders(len(rows),L_BATCH,seed)
    steps=a["steps"]
    assert steps>=math.ceil(len(rows)/L_BATCH)
    trace=[]; visits=0; seen=set(); order_hash=hashlib.sha256()
    for j in range(steps):
        check()
        idx=next(ls)
        visits+=len(idx)
        seen.update(idx)
        order_hash.update(json.dumps(idx,separators=(",",":")).encode("ascii")+b"\n")
        opt.zero_grad(set_to_none=True)
        z=enc.project(x[idx],mask[idx])
        gl=symmetric(z,text[idx],labels[idx],temp)
        gl.backward()
        torch.nn.utils.clip_grad_norm_(tail+head,1.,error_if_nonfinite=True)
        opt.step()
        trace.append(float(gl.detach()))
        if j==0 or (j+1)%48==0 or j+1==steps:
            print("L-only train",ds,j+1,"/",steps,"loss",trace[-1],flush=True)
    assert len(seen)==len(rows),"The labeled budget did not cover every training image"
    change=math.sqrt(sum(float((p.detach().cpu()-q).square().sum()) for p,q in zip(tail,original)))
    assert change>0 and math.isfinite(change)
    tensors={k:v.detach().cpu().clone() for k,v in enc.model.named_parameters() if v.requires_grad}
    tensor_save(fn.with_suffix(".pt"),dict(ds=ds,model=NAME,tensors=tensors))
    save(fn.with_suffix(".json"),dict(ds=ds,model=NAME,train_objective="labeled_only",
                    pairs=0,unique_regions=0,region_weight=0,first_region_grad=None,labels=len(rows),
                    steps=steps,seed=seed,train_manifest=inp["source"],label_list_sha256=manifest_hash,
                    ordered_l_batches_sha256=order_hash.hexdigest(),l_visits=visits,unique_l_images_visited=len(seen),
                    trainable=trainable,tail_update=change,losses=trace))
    print("L-only fit complete",ds,steps,"steps",visits,"labeled visits",flush=True)

def evaluate(ds):
    from .transfer_v2_eval import evaluate as score
    copy_validation_regions(ds,V3)
    score(ds,NAME,labeled_only=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    {"fit":fit,"eval":evaluate}[sys.argv[1]](sys.argv[2])

