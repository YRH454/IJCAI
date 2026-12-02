"""Paired five-arm continuation. Evaluation is a separate process after all weights freeze."""
import time, random, math
from inputs import HERE,OLD,MERGE,SEEDS,ext,torch,hidden
F=torch.nn.functional
ARMS=["heads_global","heads_local","tail_global","tail_local","tail_shifted"]
STEPS=24
def batches(start,stop,seed):
    ids=list(range(start,stop));random.Random(seed).shuffle(ids)
    return [ids[len(ids)*j//STEPS:len(ids)*(j+1)//STEPS] for j in range(STEPS)]
def rawloss(iv,tx,scale,signature):
    logits=(iv @ tx.T)*scale
    pos=logits.masked_fill(signature[:,None]!=signature[None,:],-torch.inf)
    return .5*(logits.logsumexp(1)-pos.logsumexp(1)+logits.logsumexp(0)-pos.logsumexp(0))
def fit():
    _,rt,model,_,_,names,_,start=ext.base_model()
    rt.protect_raw_annotations()
    source=ext.read(OLD/"plan.json")
    assert source["initial_model_state_sha256"]==start
    cr=ext.read(HERE/"train_cache.json"); assert ext.sha(HERE/"train_cache.pt")==cr["sha256"]
    pack=torch.load(HERE/"train_cache.pt",map_location="cpu",weights_only=True,mmap=True)
    assert pack["base"]==start
    n=len(pack["ids"]); assert n==1191
    owner={}
    pos=torch.zeros(len(pack["facts"]),256,dtype=torch.long); shift=torch.zeros_like(pos)
    for j,f in enumerate(pack["facts"]):
        owner.setdefault(f["owner"],[]).append(j); pos[j,f["pos"]]=1; shift[j,f["shift"]]=1
    assert len(owner)==459 and len(pos)==626
    par=dict(model.named_parameters()); tail=[k for k in par if k.startswith("vision_model.encoder.layers.%d.mlp."%(len(model.vision_model.encoder.layers)-1))]
    assert len(tail)==4 and set(names).isdisjoint(tail)
    original={k:par[k].detach().cpu().clone() for k in tail}
    locked=lambda:rt.state_digest({k:v for k,v in model.state_dict().items() if k not in names+tail})
    locked_hash=locked()
    plans={str(s):dict(L=batches(0,732,s+100),U=batches(732,1191,s+4000)) for s in SEEDS}
    ref={}; oldhash=ext.sha(OLD/"plan.json")
    for s in SEEDS:
        p=OLD/f"seed_{s}"/MERGE/"trainable.pt"
        h=ext.sha(p); summ=ext.read(p.with_name("summary.json"))
        assert h==summ["weight_sha256"] and summ["seed"]==s
        ref[str(s)]=h
    protocol=dict(status="frozen_before_training",arms=ARMS,seeds=list(SEEDS),orders=plans,steps=STEPS,images=pack["ids"],
                  initialization=ref,old_plan=oldhash,train_prefix=cr["sha256"],backbone=start,locked_hash=locked_hash,
                  heads=names,tail=tail,tail_numel=sum(par[k].numel() for k in tail),
                  weights=dict(labeled_global=1.,pseudo_global=.18,regional=.10),lr_heads=3e-6,lr_tail=1e-6,
                  optimizer="AdamW, weight decay 0.01, clip all gradients to 1, FP32 parameters with autocast forward",
                  region="bidirectional equal-image contribution; identical text multipositive; same-size shifted masks are not confirmed negatives",
                  primary="dev T2I MRR, tail_local vs tail_global",others="tail_local vs initial, heads_local, tail_shifted; 2x2 interaction",
                  train_code=ext.sha(HERE/"fit.py"),prefix_code=ext.sha(HERE/"inputs.py"),test_used=False,hidden_u_text_used=False)
    proto=HERE/"protocol.json"
    if proto.exists(): assert ext.read(proto)==protocol
    else: ext.dump(proto,protocol)
    ph=ext.sha(proto); logs={}
    def proj_text(ii):
        return F.normalize(model.longtext_head(pack["text"][ii].cuda()).float(),dim=-1)
    for s in SEEDS:
        w=torch.load(OLD/f"seed_{s}"/MERGE/"trainable.pt",weights_only=True,map_location="cpu")
        assert w["arm"]==MERGE and w["seed"]==s and w["plan_sha256"]==oldhash and set(w["tensors"])==set(names)
        for arm in ARMS:
            dest=HERE/f"seed_{s}"/arm;dest.mkdir(parents=True,exist_ok=True)
            path=dest/"weights.pt"; receipt=dest/"receipt.json"; key=f"{s}/{arm}"
            if receipt.exists():
                logs[key]=ext.read(receipt); assert logs[key]["protocol"]==ph and ext.sha(path)==logs[key]["sha256"]
                continue
            rt.seed_all(s); model.eval(); model.load_state_dict(dict(w["tensors"],**original),strict=False)
            tune=arm.startswith("tail"); local=arm in ("heads_local","tail_local","tail_shifted")
            for k in tail: par[k].requires_grad_(tune)
            train_names=names+(tail if tune else [])
            assert {k for k,p in par.items() if p.requires_grad}==set(train_names)
            active=[par[k] for k in train_names]
            groups=[dict(params=[par[k] for k in names],lr=3e-6)]
            if tune: groups.append(dict(params=[par[k] for k in tail],lr=1e-6))
            optim=torch.optim.AdamW(groups,weight_decay=.01); scaler=torch.amp.GradScaler("cuda",init_scale=64.)
            steps=[]; t0=time.perf_counter()
            for j,(li,ui) in enumerate(zip(plans[str(s)]["L"],plans[str(s)]["U"])):
                ids=li+ui; ml=len(li)
                optim.zero_grad(set_to_none=True); model.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    h=hidden(model,pack["x"][ids].cuda())
                    gi=F.normalize(model.vision_model.head(h,pack["mask"][ids].cuda()).float(),dim=-1)
                    gt=proj_text(ids)
                scale=model.logit_scale.float().exp()
                sup=rawloss(gi[:ml],gt[:ml],scale,pack["sign"][li].cuda()).mean()
                pseudo=(rawloss(gi[ml:],gt[ml:],scale.detach(),pack["sign"][ui].cuda())*pack["weights"][ui].cuda()).mean()
                total=sup+.18*pseudo; region=None; rg=None; fj=[]
                if local:
                    fj=[f for u in ui for f in owner[u]]
                    lookup={item:ii for ii,item in enumerate(ids)}
                    rep=[lookup[pack["facts"][f]["owner"]] for f in fj]
                    wt=torch.tensor([1./len(owner[pack["facts"][f]["owner"]]) for f in fj],device="cuda")
                    tid=[n+f for f in fj]
                    with torch.autocast("cuda",dtype=torch.float16):
                        iv=F.normalize(model.vision_model.head(h[rep],(shift if arm=="tail_shifted" else pos)[fj].cuda()).float(),dim=-1)
                        tx=proj_text(tid)
                    region=(rawloss(iv,tx,scale.detach(),pack["sign"][tid].cuda())*wt).sum()/len(ui)
                    total=total+.10*region
                    if j==0:
                        target=par[tail[0]] if tune else model.vision_model.head.probe
                        rg=float(torch.autograd.grad(region,target,retain_graph=True)[0].float().norm())
                        assert math.isfinite(rg) and rg>0
                prev=scaler.get_scale();scaler.scale(total).backward();scaler.unscale_(optim)
                gn=float(torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True))
                scaler.step(optim);scaler.update();assert scaler.get_scale()>=prev
                steps.append(dict(step=j+1,sup=float(sup.detach()),pseudo=float(pseudo.detach()),region=float(region.detach()) if local else None,
                                  region_grad_first=rg,grad_norm=gn,n_l=ml,n_u=len(ui),n_f=len(fj)))
            delta=math.sqrt(sum(float((par[k].detach().cpu()-original[k]).square().sum()) for k in tail))
            assert (delta>0)==tune and sum(i["n_l"] for i in steps)==732 and sum(i["n_u"] for i in steps)==459 and sum(i["n_f"] for i in steps)==(626 if local else 0)
            ext.save(torch,path,dict(protocol=ph,arm=arm,seed=s,tensors={k:par[k].detach().cpu().clone() for k in train_names}))
            logs[key]=dict(sha256=ext.sha(path),protocol=ph,arm=arm,seed=s,tail_delta_l2=delta,steps=steps,seconds=time.perf_counter()-t0)
            ext.dump(receipt,logs[key]); print("trained",s,arm,"tail delta",round(delta,6),"sec",round(logs[key]["seconds"],1),flush=True)
    assert locked()==locked_hash and len(logs)==15
    ext.dump(HERE/"trained.json",dict(status="complete",protocol=ph,original_untouched=True,
                                     weights={k:v["sha256"] for k,v in logs.items()}))
if __name__=="__main__": fit()
