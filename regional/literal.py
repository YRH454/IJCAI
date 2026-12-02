"""Supplement: actual proper substrings of each image's original global pseudo-caption."""
import random,sys,math
from inputs import HERE,OLD,MERGE,SEEDS,ext,torch,hidden,training,ROOT
from fit import rawloss
F=torch.nn.functional
SUB=HERE/"literal"; SUB.mkdir(exist_ok=True)
ARMS=("literal_pos","literal_shift")
def select():
    rows,text,fs,_=training()
    take=[]
    for j,f in enumerate(fs):
        s=ext.canonical(f["span"]); c=ext.canonical(text[f["owner"]])
        if s!=c and s in c:
            take.append(j)
    return fs,take
def plan():
    proto=ext.read(HERE/"protocol.json")
    fs,take=select(); owners=sorted({fs[j]["owner"] for j in take})
    assert len(take)==74 and len(owners)==48
    batches={}
    for s in SEEDS:
        order=owners.copy();random.Random(s+6100).shuffle(order)
        batches[str(s)]={str(i*4+4):[j for u in order[8*i:8*i+8] for j in take if fs[j]["owner"]==u] for i in range(6)}
    p=dict(parent=ext.sha(HERE/"protocol.json"),selection="nonempty canonical literal proper substring of same global pseudo caption",
           fact_ids=take,owners=owners,arms=list(ARMS),seeds=list(SEEDS),local_batches=batches,
           global_comparator="tail_global from parent, same initializer, common losses, batch order and optimizer",
           regional_weight=.1,regional_steps=[4,8,12,16,20,24],lr_heads=3e-6,lr_tail=1e-6,
           primary="T2I MRR vs tail_global and literal_shift; fixed-budget diagnostic in 48 selected training images",
           script_sha256=ext.sha(HERE/"literal.py"),test_used=False)
    dest=SUB/"plan.json"
    if dest.exists(): assert p==ext.read(dest)
    else: ext.dump(dest,p)
    return p,proto
def fit():
    _,rt,model,_,_,names,_,_=ext.base_model();rt.protect_raw_annotations()
    p,parent=plan(); ph=ext.sha(SUB/"plan.json");tail=parent["tail"]; params=dict(model.named_parameters())
    original={k:params[k].detach().cpu().clone() for k in tail}
    pack=torch.load(HERE/"train_cache.pt",map_location="cpu",weights_only=True,mmap=True)
    assert pack["base"]==parent["backbone"] and ext.sha(HERE/"train_cache.pt")==parent["train_prefix"]
    facts=pack["facts"]; fs,take=select();assert fs==facts and p["fact_ids"]==take
    all_n=names+tail;active=[params[k] for k in all_n]
    for k in tail: params[k].requires_grad_(True)
    assert {k for k,v in params.items() if v.requires_grad}==set(all_n)
    refs={}
    for s in SEEDS:
        ck=OLD/f"seed_{s}"/MERGE/"trainable.pt";assert ext.sha(ck)==parent["initialization"][str(s)]
        w=torch.load(ck,map_location="cpu",weights_only=True)["tensors"]
        for arm in ARMS:
            dest=SUB/f"seed_{s}"/arm;dest.mkdir(parents=True,exist_ok=True)
            out=dest/"weights.pt";rec=dest/"receipt.json";key=f"{s}/{arm}"
            if rec.exists():
                old=ext.read(rec);assert old["plan"]==ph and old["sha256"]==ext.sha(out);refs[key]=old["sha256"];continue
            rt.seed_all(s);model.eval();model.load_state_dict({**original,**w},strict=False)
            opt=torch.optim.AdamW([dict(params=[params[k] for k in names],lr=3e-6),dict(params=[params[k] for k in tail],lr=1e-6)],weight_decay=.01)
            scaler=torch.amp.GradScaler("cuda",init_scale=64.); scores=[];steps=parent["orders"][str(s)]
            for j,(li,ui) in enumerate(zip(steps["L"],steps["U"]),1):
                ids=li+ui;n=len(li);model.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    h=hidden(model,pack["x"][ids].cuda())
                    gi=F.normalize(model.vision_model.head(h,pack["mask"][ids].cuda()).float(),dim=-1)
                    gt=F.normalize(model.longtext_head(pack["text"][ids].cuda()).float(),dim=-1)
                sc=model.logit_scale.float().exp()
                sup=rawloss(gi[:n],gt[:n],sc,pack["sign"][li].cuda()).mean()
                pseudo=(rawloss(gi[n:],gt[n:],sc.detach(),pack["sign"][ui].cuda())*pack["weights"][ui].cuda()).mean()
                loss=sup+.18*pseudo; ix=p["local_batches"][str(s)].get(str(j))
                if ix:
                    oo=[facts[k]["owner"] for k in ix]; uniq=list(dict.fromkeys(oo)); assert len(uniq)==8
                    mm=torch.zeros(len(ix),256,dtype=torch.long)
                    for t,k in enumerate(ix): mm[t,facts[k]["pos" if arm=="literal_pos" else "shift"]]=1
                    tx=[len(pack["ids"])+k for k in ix]
                    with torch.autocast("cuda",dtype=torch.float16):
                        reg=hidden(model,pack["x"][uniq].cuda())[[uniq.index(u) for u in oo]]
                        ri=F.normalize(model.vision_model.head(reg,mm.cuda()).float(),dim=-1)
                        tt=F.normalize(model.longtext_head(pack["text"][tx].cuda()).float(),dim=-1)
                    regional=(rawloss(ri,tt,sc.detach(),pack["sign"][tx].cuda())*torch.tensor([1/oo.count(u) for u in oo],device="cuda")).sum()/8
                    loss=loss+.10*regional
                    scores.append(dict(step=j,n_f=len(ix),loss=float(regional.detach())))
                before=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True);scaler.step(opt);scaler.update();assert scaler.get_scale()>=before
            assert sum(r["n_f"] for r in scores)==74
            delta=math.sqrt(sum(float((params[k].detach().cpu()-original[k]).square().sum()) for k in tail));assert delta>0
            ext.save(torch,out,dict(arm=arm,seed=s,plan=ph,tensors={k:params[k].detach().cpu().clone() for k in all_n}))
            refs[key]=ext.sha(out);ext.dump(rec,dict(plan=ph,sha256=refs[key],regional_steps=scores,tail_delta_l2=delta))
            print("trained literal",s,arm,flush=True)
    assert rt.state_digest({k:v for k,v in model.state_dict().items() if k not in all_n})==parent["locked_hash"]
    ext.dump(SUB/"trained.json",dict(plan=ph,weights=refs))
@torch.inference_mode()
def evaluation():
    from eval_agriculture import rank_rows,score_ranks
    import numpy as np
    proof=ext.read(SUB/"trained.json");p=ext.read(SUB/"plan.json"); assert len(proof["weights"])==6 and proof["plan"]==ext.sha(SUB/"plan.json")
    par=ext.read(HERE/"protocol.json");base_r=ext.read(HERE/"ranks.json");parentmetrics=ext.read(HERE/"metrics.json"); assert parentmetrics["rank_sha256"]==ext.sha(HERE/"ranks.json")
    _,rt,model,_,_,_,_,_=ext.base_model(); dev=torch.load(HERE/"dev_cache.pt",map_location="cpu",weights_only=True,mmap=True)
    tc=torch.load(ROOT/"supervised_fraction_20261118_01/validation_frozen_cache/frozen_fp32.pt",map_location="cpu",weights_only=True,mmap=True)
    assert base_r["ids"]==dev["ids"]==tc["image_ids"]
    ranks={};metrics={}
    for s in SEEDS:
        ranks[str(s)]={};metrics[str(s)]={}
        for arm in ARMS:
            path=SUB/f"seed_{s}"/arm/"weights.pt"; assert ext.sha(path)==proof["weights"][f"{s}/{arm}"]
            wx=torch.load(path,map_location="cpu",weights_only=True);assert wx["plan"]==proof["plan"] and set(wx["tensors"])==set(par["heads"]+par["tail"])
            model.load_state_dict(wx["tensors"],strict=False)
            image=torch.cat([F.normalize(model.vision_model.head(hidden(model,dev["x"][i:i+4].cuda()),dev["mask"][i:i+4].cuda()).float(),dim=-1).cpu() for i in range(0,1000,4)])
            txt=torch.cat([F.normalize(model.longtext_head(tc["text_pool"][i:i+16].cuda()).float(),dim=-1).cpu() for i in range(0,1000,16)])
            scores=(txt@image.T*float(model.logit_scale.exp())+float(model.logit_bias)).numpy()
            rs=dict(T2I=rank_rows(scores,base_r["ids"]),I2T=rank_rows(scores.T,base_r["queries"]))
            ranks[str(s)][arm]={d:v["ranks"] for d,v in rs.items()}; metrics[str(s)][arm]={d:score_ranks(v) for d,v in rs.items()}
            print("validated literal",s,arm,metrics[str(s)][arm],flush=True)
    means={arm:{d:{k:float(np.mean([metrics[str(s)][arm][d][k] for s in SEEDS])) for k in ("R@1","R@5","R@10","MRR")} for d in ("T2I","I2T")} for arm in ARMS}
    rng=np.random.default_rng(20261202); counts=rng.multinomial(1000,np.full(1000,.001),size=10000).astype(np.float32)
    contrasts={}
    for comp in ("tail_global","literal_shift","initial"):
        contrasts[comp]={}
        for d in ("T2I","I2T"):
            deltas=[]
            for s in SEEDS:
                ref=(ranks if comp=="literal_shift" else base_r["by_seed"])[str(s)][comp][d]
                deltas.append(1/np.asarray(ranks[str(s)]["literal_pos"][d])-1/np.asarray(ref))
            v=np.mean(deltas,axis=0);contrasts[comp][d]=dict(delta=float(v.mean()),ci=np.quantile(counts@v.astype(np.float32)/1000,[.025,.975]).tolist())
    ext.dump(SUB/"ranks.json",ranks);ext.dump(SUB/"metrics.json",dict(seeds=metrics,means=means,contrasts=contrasts,plan=proof["plan"],split="dev"))
if __name__=="__main__": {"plan":plan,"fit":fit,"eval":evaluation}[sys.argv[1]]()
