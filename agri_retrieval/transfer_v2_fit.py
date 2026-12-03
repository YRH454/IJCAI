"""Fit visual FFN and projection/pooling head on V2's global + object-region objective."""
import math
import random
import sys
import torch

from .transfer_data import OUT, check, load, read, root, save, tensor_save
from .transfer_fit import symmetric
from .transfer_v2_data import PREV
from .transfer_v2_match import FULL, region_stream
from .transfer_v2_siglip import encoder_for

SEED=20261203
LOCAL_WEIGHT=.25
MIN_STEPS=96
U_BATCH=32
L_BATCH=32

def orders(n,b,seed):
    if n<2:
        raise ValueError("At least two training rows are required")
    rng=random.Random(seed)
    parts=math.ceil(n/b)
    while True:
        z=list(range(n))
        rng.shuffle(z)
        for j in range(parts):
            yield z[n*j//parts:n*(j+1)//parts]

def training_cache(ds,name,enc,inp,pairs):
    d=OUT/ds/("features_"+name)
    d.mkdir(parents=True,exist_ok=True)
    n=len(pairs)
    rows=inp["u"]
    shards=[]
    for i in range(0,n,192):
        check()
        p=d/f"{i:06}.pt"
        sl=pairs[i:i+192]
        keys=[(q["image_id"],q["box"],q["phrase"]) for q in sl]
        if p.exists():
            a=load(p)
            assert a["keys"]==keys
            del a
        else:
            x,mask,_=region_stream(enc,[root(ds)/rows[r["u"]]["image_path"] for r in sl],
                                   [[r["box"]] for r in sl],keep_activations=True)
            assert len(x)==len(sl) and torch.isfinite(x).all()
            tensor_save(p,dict(x=x,mask=mask,keys=keys))
            del x,mask
        shards.append(p)
        if (i//192)%8==0 or i+192>=n:
            print("region activations",ds,name,min(i+192,n),"/",n,flush=True)
    return [load(p) for p in shards]

def fit(ds,name):
    d=OUT/ds; target=d/(name+"_fit.pt"); receipt=d/(name+"_fit.json")
    if target.exists() and receipt.exists():return
    check()
    inp=read(d/"input.json")
    mapped=read(d/"mapping.json")
    pairs=mapped["pairs"]
    assert mapped["source"]==inp["source"]
    assert len({p["phrase"] for p in pairs})>=8, "Too few distinct supported region phrases"
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    enc=encoder_for(name)
    l=inp["l"]
    if name=="siglip2":
        x,mask,_=region_stream(enc,[root(ds)/r["image_path"] for r in l],
                              [[FULL] for _ in l],keep_activations=True)
        old=dict(x=x,mask=mask,text_l=enc.texts([r["text"] for r in l]),source=inp["source"],
                 l_ids=[r["image_id"] for r in l])
        del x,mask
    else:
        old=load(PREV/ds/(name+"_train.pt"))
    assert old["source"]==inp["source"] and old["l_ids"]==[r["image_id"] for r in l]
    phrases=sorted({r["phrase"] for r in pairs})
    code={t:i for i,t in enumerate(phrases)}
    texts=enc.texts(phrases).cuda()
    ll=[r["text"].casefold().strip() for r in l]
    l_codes={t:i for i,t in enumerate(sorted(set(ll)))}
    l_labels=torch.tensor([l_codes[t] for t in ll],device="cuda")
    l_text=old["text_l"].cuda()
    u_labels=torch.tensor([code[v["phrase"]] for v in pairs],device="cuda")
    cache=training_cache(ds,name,enc,inp,pairs)
    enc.enable_training()
    tail=list(enc.block.mlp.parameters())
    head=list(enc.head.parameters())
    assert {id(p) for p in tail+head}=={id(p) for p in enc.model.parameters() if p.requires_grad}
    original=[p.detach().cpu().clone() for p in tail]
    opt=torch.optim.AdamW([{"params":tail,"lr":4e-6},{"params":head,"lr":1e-5}],weight_decay=.01)
    temp=float(enc.model.logit_scale.exp().clamp(max=100))
    steps=max(MIN_STEPS,math.ceil(len(pairs)/U_BATCH),math.ceil(len(l)/L_BATCH))
    ls,us=orders(len(l),L_BATCH,SEED),orders(len(pairs),U_BATCH,SEED+1)
    trace,visited=[],set()
    locnorm=None
    for j in range(steps):
        check()
        li,ui=next(ls),next(us)
        visited.update(ui)
        ux=torch.stack([cache[i//192]["x"][i%192] for i in ui])
        um=torch.stack([cache[i//192]["mask"][i%192] for i in ui])
        opt.zero_grad(set_to_none=True)
        z=enc.project(torch.cat([old["x"][li],ux]),torch.cat([old["mask"][li],um]))
        gl=symmetric(z[:len(li)],l_text[li],l_labels[li],temp)
        rg=symmetric(z[len(li):],texts[u_labels[ui]],u_labels[ui],temp)
        if j==0:
            locnorm=float(torch.autograd.grad(rg,tail[0],retain_graph=True)[0].norm())
            assert math.isfinite(locnorm) and locnorm>0
        (gl+LOCAL_WEIGHT*rg).backward()
        torch.nn.utils.clip_grad_norm_(tail+head,1.,error_if_nonfinite=True)
        opt.step()
        trace.append((float(gl.detach()),float(rg.detach())))
        if j==0 or (j+1)%24==0 or j==steps-1:
            print("train",ds,name,j+1,"/",steps,"used",len(visited),"loss",trace[-1],flush=True)
    assert len(visited)==len(pairs)
    update=math.sqrt(sum(float((p.detach().cpu()-q).square().sum()) for p,q in zip(tail,original)))
    assert update>0
    tensors={k:v.detach().cpu().clone() for k,v in enc.model.named_parameters() if v.requires_grad}
    tensor_save(target,dict(ds=ds,model=name,tensors=tensors))
    save(receipt,dict(ds=ds,model=name,steps=steps,seed=SEED,labels=len(l),pairs=len(pairs),
                      unique_regions=len(visited),images=mapped["stats"]["images"],region_weight=LOCAL_WEIGHT,
                      first_region_grad=locnorm,tail_update=update,
                      trainable=list(tensors),losses=trace,train_manifest=inp["source"]))
    print("fit complete",ds,name,"actual FFN update",update,flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    fit(*sys.argv[1:])

