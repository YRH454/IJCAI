"""Replay the paired agricultural head training from private prefixes and a locked schedule."""
import argparse
import json
import math
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from common import WORK, ROOT, protect_raw_annotations, read_manifests, sha256
from prefixes import auxiliary, encode_text, load_checked_cache, verify_image_shard

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
from runtime import load_model, seed_all, state_digest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agri_retrieval.training_seeds import agricultural_order, order_hash

ARM = "ours_3695_merged"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def prepare(run, seed):
    protect_raw_annotations()
    labels, unpaired=read_manifests(WORK/"anchor_contrast_20261121_01"/"subset")
    u={r["image_id"]:r["image"] for r in unpaired}
    path=run/"training_rows.jsonl";plan=read(run/"plan.json")
    if sha256(path)!=plan["training_manifest_sha256"] or plan["test_used"] or plan["hidden_u_text_used"]:
        raise ValueError("Unverified recipe or incorrect split")
    rows=[json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    l=agricultural_order(plan,seed,len(labels)); old=plan["old_sequence"];new=plan["new_sequences"][ARM]
    ids=[i for step in old+new for b in step for i in b]
    if (len(l)!=len(old) or len(l)!=len(new) or len(l)!=84 or sum(map(len,l))!=10248
        or sorted(ids)!=list(range(3695)) or any(not b or min(b)<0 or max(b)>=len(labels) for b in l)
        or len({r["image_id"] for r in rows})!=len(rows)):
        raise ValueError("Changed schedule or repeated image")
    if any(r["image"]!=u.get(r["image_id"]) or not r["caption"].strip() or not 0<r["weight"]<=1 for r in rows):
        raise ValueError("Pseudo-pair is outside the legal U manifest")
    return plan,labels,rows,l,old,new


def load_images(rows, needed):
    ids=[rows[i]["image_id"] for i in needed]; idx={s:i for i,s in enumerate(ids)}
    source=WORK/"sclip_20261118_01"/"cache";ip=source/"index.json";cache=read(ip)
    if (not cache["complete"] or not cache["metadata"]["image_only"] or cache["metadata"]["u_semantic_fields"]!=0
        or sha256(ip)!=read(ROOT/"image_features.json")["image_cache_index_sha256"]):
        raise ValueError("Not the frozen image-only cache")
    h=torch.empty((len(ids),256,768),dtype=torch.float16); m=torch.zeros(h.shape[:2],dtype=torch.bool)
    seen=set()
    for rec in cache["image_shards"]:
        matches=[(j,idx[k]) for j,k in enumerate(rec["image_ids"]) if k in idx]
        if not matches: continue
        v=verify_image_shard(source/rec["path"],rec)
        src,dest=map(list,zip(*matches))
        if seen.intersection(dest):raise ValueError("Duplicate image in cache")
        seen.update(dest); h[dest]=v["hidden"][src];m[dest]=v["attention_mask"][src].bool()
    if len(seen)!=len(ids) or not m.any(1).all():raise ValueError("Missing image prefix")
    return h,m


def combined_step(model, lc, batch, branches, opt, scaler):
    """Each auxiliary gradient is measured against the same supervised head gradient."""
    pars=[p for p in model.parameters() if p.requires_grad]
    heads=[p for n,p in model.named_parameters() if p.requires_grad and n!="logit_scale"]
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda",dtype=torch.float16):
        iv=F.normalize(model.vision_model.head(lc["hidden"][batch].cuda(),lc["attention_mask"][batch].cuda()).float(),dim=-1)
        tx=F.normalize(model.longtext_head(lc["text_pool"][batch].cuda()).float(),dim=-1)
    logits=model.logit_scale.float().exp()*(iv@tx.T)
    ii=torch.arange(len(iv),device=iv.device)
    sup=(F.cross_entropy(logits,ii)+F.cross_entropy(logits.T,ii))/2
    scale=scaler.get_scale()
    scaler.scale(sup).backward()
    gs=[p.grad.detach().float().clone()/scale for p in heads]
    def norm(g):
        # The published protocol takes the final square root in Python float.
        return math.sqrt(float(torch.stack([x.square().sum() for x in g]).sum()))
    sn=norm(gs); ratios=[]
    if not math.isfinite(sn) or sn<=0: raise ValueError("Invalid supervised gradient")
    for objective,cap in branches:
        loss=objective(); gu=[g.detach().float()/scale for g in torch.autograd.grad(loss*scale,heads)]
        gn=norm(gu)
        if not math.isfinite(gn) or gn<=0:raise ValueError("Invalid auxiliary gradient")
        gain=min(cap,.18*sn/gn); ratios.append(gain*gn/sn)
        gs=[a+gain*b for a,b in zip(gs,gu)]
    scaler.unscale_(opt)
    for p,g in zip(heads,gs):p.grad.copy_(g)
    torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
    scaler.step(opt);scaler.update()
    if scaler.get_scale()<scale: raise RuntimeError("AMP skipped update")
    return dict(supervised_loss=float(sup.detach()),auxiliary_norm_ratios=ratios)


def fit(args):
    plan,labels,rows,order,old,new=prepare(args.run,args.seed)
    print("Protocol verified: 732 labeled, 3,695 unique pseudo-pairs, 84 steps, 10,248 labeled exposures.",flush=True)
    print(f"seed={args.seed} labeled_order_sha256={order_hash(order)}",flush=True)
    if args.preflight:return
    if args.output is None or args.output.exists():raise ValueError("Training needs a new --output directory")
    seed_all(args.seed);torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError("Agricultural training requires CUDA")
    model,_,tok,names=load_model();model.float().eval()
    if state_digest(model.state_dict())!=plan["initial_model_state_sha256"] or names!=plan["trainable_names"]:
        raise ValueError("Wrong starting model or trainable heads")
    model.vision_model.head.train();model.longtext_head.train()
    lc=load_checked_cache(WORK/"anchor_contrast_20261121_01/subset/cache",labels,[])
    if lc["index"]["metadata"]["l_manifest_sha256"]!=sha256(WORK/"anchor_contrast_20261121_01/subset/L.jsonl"):
        raise ValueError("Wrong labeled cache")
    steps=1 if args.one_step else len(order)
    if args.arm=="paired":
        needed=sorted({i for part in (old[:steps],new[:steps]) for step in part for b in step for i in b})
        # Keep the original encoding order, including otherwise unused candidate captions.
        pool,sig,_,stats=encode_text(model,tok,rows,list(range(len(rows))),torch)
        if stats!=plan["token_stats"]:raise ValueError("Text tokenization differs")
        h,m=load_images(rows,needed); loc={j:i for i,j in enumerate(needed)}
        pool=pool[needed];sig=sig[needed];w=torch.tensor([rows[i]["weight"] for i in needed])
        def term(batches):
            count=sum(map(len,batches))
            return sum(auxiliary(model,h,m,pool,[loc[j] for j in b],range(len(h)),sig,w,torch)*(len(b)/count) for b in batches)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda",init_scale=128.)
    logs=[]
    for j,b in enumerate(order[:steps]):
        branches=[] if args.arm=="supervised" else [(lambda:term(old[j]),6.),(lambda:term(new[j]),math.inf)]
        logs.append(combined_step(model,lc,b,branches,opt,scaler))
    frozen=state_digest({k:v for k,v in model.state_dict().items() if k not in names})
    if frozen!=plan["frozen_hash"]:raise RuntimeError("Frozen backbone changed")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.save(dict(arm=args.arm,seed=args.seed,tensors={k:model.state_dict()[k].cpu() for k in names}),args.output/"heads.pt")
    receipt=dict(seed=args.seed,arm=args.arm,steps=steps,smoke=bool(args.one_step),plan_sha256=sha256(args.run/"plan.json"),
                 ordered_l_batches_sha256=order_hash(order[:steps]),
                 weights_sha256=sha256(args.output/"heads.pt"),updates=logs)
    (args.output/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,default=WORK/"IJCAI/main_run_20261201/agriculture_merge_20261202")
    ap.add_argument("--seed",type=int,default=202612011)
    ap.add_argument("--arm",choices=("supervised","paired"),default="paired")
    ap.add_argument("--output",type=Path);ap.add_argument("--preflight",action="store_true")
    ap.add_argument("--one-step",action="store_true",help="Smoke run; not a retrieval result")
    fit(ap.parse_args())
