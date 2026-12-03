"""Fit one method: global labeled captions plus regional cross-image pseudo pairs."""
import sys,random,math
from collections import Counter
import numpy as np
import torch
from .transfer_data import *
from .transfer_encode import Encoder
SEED=20261202
STEPS=48
def batch_order(n,b,seed):
    if n<2:raise ValueError("Not enough distinct training examples")
    rng=random.Random(seed);ans=[]
    while len(ans)<STEPS:
        z=list(range(n));rng.shuffle(z);parts=max(1,math.ceil(n/b))
        for j in range(parts):ans.append(z[n*j//parts:n*(j+1)//parts])
    return ans[:STEPS]
def symmetric(iv,tv,keys,tau):
    raw=(iv@tv.T)*tau
    eq=keys[:,None]==keys[None,:];pos=raw.masked_fill(~eq,-torch.inf)
    return .5*((raw.logsumexp(1)-pos.logsumexp(1)).mean()+(raw.logsumexp(0)-pos.logsumexp(0)).mean())
def fit(ds,name):
    check();d=OUT/ds;inp=read(d/"input.json");mapping=read(d/"mapping.json");pairs=mapping["pairs"]
    proof=d/(name+"_fit.json");target=d/(name+"_fit.pt")
    if proof.exists() and target.exists():return
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED);torch.set_num_threads(4)
    enc=Encoder(name);enc.enable_training();model=enc.model
    p=load(d/(name+"_train.pt"));assert p["source"]==mapping["stats"]["source"]==inp["source"]
    phrases=load(d/(name+"_phrases.pt"))
    assert all(phrases["texts"][c["t"]]==c["phrase"] for c in pairs)
    labels=[r["text"].casefold().strip() for r in inp["l"]];nl=len(labels)
    ls=torch.tensor([sorted(set(labels)).index(t) for t in labels])
    reg=[nl+x["u"]*len(BOX)+x["box"] for x in pairs];ti=[x["t"] for x in pairs]
    if len(set(ti))<2:raise ValueError("Not enough different region phrases to fit")
    lo=batch_order(nl,32,SEED);uo=batch_order(len(pairs),24,SEED+1)
    tail=list(enc.block.mlp.parameters());head=list(enc.head.parameters())
    assert set(id(x) for x in tail+head)=={id(p) for p in model.parameters() if p.requires_grad}
    original=[t.detach().cpu().clone() for t in tail]
    opt=torch.optim.AdamW([{"params":tail,"lr":4e-6},{"params":head,"lr":1e-5}],weight_decay=.01)
    trace=[];temp=float(enc.model.logit_scale.exp().float().clamp(max=100))
    for j,(li,ui) in enumerate(zip(lo,uo)):
        check(); opt.zero_grad(set_to_none=True);ri=[reg[i] for i in ui];tx=[ti[i] for i in ui]
        batch=li+ri
        vis=enc.project(p["x"][batch],p["mask"][batch])
        gl=symmetric(vis[:len(li)],p["text_l"][li].cuda(),ls[li].cuda(),temp)
        local=symmetric(vis[len(li):],phrases["vectors"][tx].cuda(),torch.tensor(tx,device="cuda"),temp)
        rg=None
        if j==0:
            rg=float(torch.autograd.grad(local,tail[0],retain_graph=True)[0].norm())
            assert math.isfinite(rg) and rg>0
        loss=gl+.25*local;loss.backward()
        torch.nn.utils.clip_grad_norm_(tail+head,1.,error_if_nonfinite=True);opt.step()
        trace.append(dict(step=j+1,l=len(li),r=len(ri),global_loss=float(gl.detach()),region_loss=float(local.detach()),local_grad_to_tail=rg))
    delta=math.sqrt(sum(float((x.detach().cpu()-y).square().sum()) for x,y in zip(tail,original)));assert delta>0
    tensors={k:v.detach().cpu().clone() for k,v in model.named_parameters() if v.requires_grad}
    tensor_save(target,dict(ds=ds,model=name,tensors=tensors))
    save(proof,dict(ds=ds,model=name,seed=SEED,steps=STEPS,labels=nl,matched_u=mapping["stats"]["images"],region_pairs=len(pairs),
                    n_trainable=sum(x.numel() for x in tensors.values()),tail_numel=sum(x.numel() for x in tail),
                    tail_change_l2=delta,trainable=list(tensors),updates=trace,unique_visited_regions=len({a for b in uo for a in b})))
    print("fitted",ds,name,len(pairs),"region pairs; actual MLP delta",delta,flush=True)

if __name__=="__main__":fit(*sys.argv[1:])
