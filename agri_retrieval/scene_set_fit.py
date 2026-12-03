"""10% L whole-caption loss + U whole-scene set and mapped crop losses."""
import hashlib, json, math, os, sys
from pathlib import Path
import torch
from .transfer_data import OUT,check,read,save,load,tensor_save,root
from .transfer_fit import symmetric
from .transfer_v2_fit import orders,L_BATCH,SEED
from .transfer_v2_match import FULL,region_stream
from .transfer_v2_siglip import encoder_for
from .scene_set_map import family,words
from .scene_set_verify import verify,semkey

W_SET,W_LOCAL=.15,.10
SHARD=64
def artifacts(ds,tag,rows,enc,frozen_dir=None):
    d=(frozen_dir or OUT/ds)/"features"/tag; out=[]
    if frozen_dir is None:d.mkdir(exist_ok=True,parents=True)
    base=root(ds)
    for i in range(0,len(rows),SHARD):
        check();rs=rows[i:i+SHARD];keys=[(q["image_id"],list(b)) for q,b in rs]
        p=d/f"{i:06d}.pt"
        if not p.exists():
            if frozen_dir is not None:raise FileNotFoundError(p)
            x,m,_=region_stream(enc,[base/r["image_path"] for r,b in rs],[[b] for r,b in rs],keep_activations=True)
            assert x.isfinite().all()
            tensor_save(p,dict(x=x,mask=m,keys=keys))
        pack=load(p);assert pack["keys"]==keys
        out.append(pack)
        if i%(SHARD*12)==0 or i+SHARD>=len(rows):
            print("cache",ds,tag,min(i+SHARD,len(rows)),"/",len(rows),flush=True)
    return out
def project(enc,c,idx):
    return enc.project(torch.stack([c[i//SHARD]["x"][i%SHARD] for i in idx]),
                       torch.stack([c[i//SHARD]["mask"][i%SHARD] for i in idx]))
def codes(lines):
    ix={v:j for j,v in enumerate(sorted(set(lines)))}
    return torch.tensor([ix[q] for q in lines],device="cuda")
def set_loss(z,t,sigs,atoms,temp):
    # Do not make a partial set repel another observation containing a shared concept.
    pos=torch.tensor([[s==r for r in sigs] for s in sigs],device=z.device)
    disjoint=torch.tensor([[not a.intersection(b) for b in atoms] for a in atoms],device=z.device)
    allowed=pos|disjoint; raw=temp*(z@t.T)
    den=raw.masked_fill(~allowed,-torch.inf)
    num=raw.masked_fill(~pos,-torch.inf)
    return .5*sum((den.logsumexp(k)-num.logsumexp(k)).mean() for k in (0,1))
def fit(ds,*,seed=SEED,frozen_dir=None,labeled_dir=None):
    check();d=OUT/ds;v3=Path(os.environ["REGION_V3"])
    labeled=labeled_dir or v3.parent/"cross_region_labeled_only"/ds
    baseline=read(labeled/"siglip2_fit.json");old=read(v3/ds/"siglip2_fit.json")
    src=frozen_dir or d
    inp=read(src/"input.json")
    if frozen_dir is None:data=verify(ds,inp)
    else:
        locked=read(src/"fit_protocol.json")
        assert src!=d and locked["mapping_sha256"]==hashlib.sha256((src/"verified_sets.json").read_bytes()).hexdigest()
        assert locked["source"]==inp["source"] and locked["steps"]==baseline["steps"]
        data=read(src/"verified_sets.json")
    torch.cuda.empty_cache()
    scenes=[q for q in data["rows"] if q["eligible"]]
    assert inp["l"]==read(labeled/"input.json")["l"] and baseline["train_manifest"]==old["train_manifest"]==inp["source"]==data["meta"]["source"]
    assert old["steps"]==baseline["steps"] and old["seed"]==SEED and baseline["seed"]==seed
    assert data["stats"]["scene_count"]==len(scenes)>=2
    l,u=inp["l"],inp["u"];pairs=[]
    for q in scenes:
        assert u[q["u"]]["image_id"]==q["image_id"] and "text" not in u[q["u"]]
        for fact in q["facts"]:
            donor=l[fact["donor"]]
            assert fact["source_span"] in donor["text"] and fact["phrase"]==fact["source_span"].casefold()
            assert donor["image_id"]==fact["source_image"] and donor["caption_id"]==fact["source_caption"]
            pairs.append((q["u"],fact))
    steps=baseline["steps"];bset=max(16,math.ceil(len(scenes)/steps));bloc=max(24,math.ceil(len(pairs)/steps))
    protocol=dict(split="train",name="whole image vs complementary visible facts",source=inp["source"],
        mapping_sha256=hashlib.sha256((src/"verified_sets.json").read_bytes()).hexdigest(),
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=seed,steps=steps,set_weight=W_SET,local_weight=W_LOCAL,set_batch=bset,region_batch=bloc,
        reference_order_sha256=baseline["ordered_l_batches_sha256"],pseudo_images=len(scenes),regions=len(pairs))
    if (d/"fit_protocol.json").exists():
        saved=read(d/"fit_protocol.json")
        # Completed historical runs are read-only. Never resume an old optimizer with new code.
        if (frozen_dir is None and (d/"siglip2_fit.pt").exists() and (d/"siglip2_fit.json").exists()
                and saved==dict(protocol,implementation="4773b2d994805d7bd8da4b18788a35b8794c2b3491a81525a668ff9ec4512c4d")):return
        assert saved==protocol
    else:save(d/"fit_protocol.json",protocol)
    if (d/"siglip2_fit.pt").exists() and (d/"siglip2_fit.json").exists():return
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    enc=encoder_for("siglip2")
    lc=artifacts(ds,"l_whole",[(q,FULL) for q in l],enc,frozen_dir)
    sc=artifacts(ds,"u_whole",[(u[q["u"]],FULL) for q in scenes],enc,frozen_dir)
    rc=artifacts(ds,"u_crops",[(u[i],f["box"]) for i,f in pairs],enc,frozen_dir)
    lt=enc.texts([q["text"] for q in l]).cuda();lk=codes([q["text"].casefold().strip() for q in l])
    cap=[q["caption"] for q in scenes];unique=sorted(set(cap));ids=codes(cap)
    assert max(len(h) for h in enc.tok(unique,add_special_tokens=True,truncation=False)["input_ids"])<=64
    st=enc.texts(unique).cuda()
    phrases=[p["phrase"] for _,p in pairs];pk=codes(phrases);pt=enc.texts(sorted(set(phrases))).cuda()
    sigs=[frozenset(" ".join(family(w) for w in f["phrase"].split()) for f in q["facts"]) for q in scenes]
    atoms=[set.union(*(words(f["phrase"])|words(f["head"])|{semkey(f["head"])} for f in q["facts"])) for q in scenes]
    enc.enable_training()
    tail=list(enc.block.mlp.parameters());head=list(enc.head.parameters())
    names={k:p for k,p in enc.model.named_parameters() if p.requires_grad}
    assert list(names)==baseline["trainable"]==old["trainable"]
    original=[p.detach().cpu().clone() for p in tail]
    opt=torch.optim.AdamW([{"params":tail,"lr":4e-6},{"params":head,"lr":1e-5}],weight_decay=.01)
    temp=float(enc.model.logit_scale.exp().clamp(max=100))
    ls,ss,rs=orders(len(l),L_BATCH,seed),orders(len(scenes),bset,seed+7),orders(len(pairs),bloc,seed+1)
    begin=0;trace=[];sg=rg=None
    resume=d/"optimizer_resume.pt"
    if resume.exists():
        c=load(resume);assert c["protocol"]==protocol
        with torch.no_grad():
            for k,v in names.items():v.copy_(c["weights"][k])
        opt.load_state_dict(c["optimizer"]);begin=c["step"];trace=c["trace"];sg=c["sg"];rg=c["rg"];del c
    digest=hashlib.sha256();vs=set();vr=set()
    for j in range(steps):
        check();li,si,ri=next(ls),next(ss),next(rs)
        digest.update(json.dumps(li,separators=(",",":")).encode("ascii")+bytes([10]))
        vs.update(si);vr.update(ri)
        if j<begin:continue
        opt.zero_grad(set_to_none=True)
        gl=symmetric(project(enc,lc,li),lt[li],lk[li],temp);gl.backward()
        joint=set_loss(project(enc,sc,si),st[ids[si]],[sigs[i] for i in si],[atoms[i] for i in si],temp)
        if j==0:sg=float(torch.autograd.grad(joint,tail[0],retain_graph=True)[0].norm())
        (W_SET*joint).backward()
        local=symmetric(project(enc,rc,ri),pt[pk[ri]],pk[ri],temp)
        if j==0:
            rg=float(torch.autograd.grad(local,tail[0],retain_graph=True)[0].norm())
            assert min(sg,rg)>0 and math.isfinite(sg+rg)
        (W_LOCAL*local).backward()
        torch.nn.utils.clip_grad_norm_(tail+head,1.,error_if_nonfinite=True);opt.step()
        trace.append([float(k.detach()) for k in (gl,joint,local)])
        if j==0 or (j+1)%32==0 or j+1==steps:
            print("joint train",ds,j+1,"/",steps,"losses",trace[-1],"grad(set,local)",sg,rg,flush=True)
        if (j+1)%48==0 and j+1<steps:
            tensor_save(resume,dict(protocol=protocol,weights={k:p.detach().cpu() for k,p in names.items()},
                optimizer=opt.state_dict(),step=j+1,trace=trace,sg=sg,rg=rg))
    assert digest.hexdigest()==baseline["ordered_l_batches_sha256"] and len(vs)==len(scenes) and len(vr)==len(pairs)
    update=math.sqrt(sum(float((p.detach().cpu()-q).square().sum()) for p,q in zip(tail,original)))
    assert math.isfinite(update) and update>0
    tensor_save(d/"siglip2_fit.pt",dict(ds=ds,model="siglip2",tensors={k:p.detach().cpu() for k,p in names.items()}))
    save(d/"siglip2_fit.json",dict(ds=ds,model="siglip2",train_objective="l_global+u_set+u_crop",seed=seed,steps=steps,
        first_set_grad=sg,first_region_grad=rg,tail_update=update,set_weight=W_SET,region_weight=W_LOCAL,
        labels=len(l),images=len(vs),three_plus=data["stats"]["three_plus"],pairs=len(pairs),unique_regions=len(vr),
        trainable=list(names),losses=trace,train_manifest=inp["source"],ordered_l_batches_sha256=digest.hexdigest()))
if __name__=="__main__":
    torch.set_num_threads(4);fit(sys.argv[1])
