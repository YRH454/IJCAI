"""Evaluate adapted region+global retrieval on complete validation galleries only."""
import copy
import sys
import numpy as np
import torch

from .transfer_data import OUT, check, load, manifests, read, root, save
from .transfer_v2_data import PREV, region_shards
from .transfer_v2_match import FULL, region_stream
from .transfer_v2_siglip import encoder_for

G_WEIGHT=.80

@torch.inference_mode()
def evaluate(ds,name,*,labeled_only=False):
    d=OUT/ds
    target=d/(name+"_dev.json")
    if target.exists():
        return
    check()
    proof=read(d/(name+"_fit.json"))
    assert proof["ds"]==ds and proof["model"]==name
    if labeled_only:
        assert proof["train_objective"]=="labeled_only" and proof["pairs"]==proof["unique_regions"]==0
        assert proof["region_weight"]==0 and proof["tail_update"]>0
    else:
        assert proof["first_region_grad"]>0
    m=manifests(ds,"validation")
    rows,qs=m["image_rows"],m["query_rows"]
    parsed=read(PREV/ds/"validation_phrases.json")
    assert parsed["ids"]==[r["caption_id"] for r in qs]
    from .transfer_v2_evidence import query_local_bank
    phr=query_local_bank(parsed["bank"])
    assert len(phr)==len({p["text"] for p in phr})
    by_query=[[] for _ in qs]
    for i,p in enumerate(phr):
        for j,span in p["donors"].items():
            assert span in qs[int(j)]["text"]
            by_query[int(j)].append(i)
    enc=encoder_for(name)
    overlay=load(d/(name+"_fit.pt"))
    assert overlay["ds"]==ds and overlay["model"]==name
    key={id(v):k for k,v in enc.model.named_parameters()}
    blk=copy.deepcopy(enc.block.mlp).float()
    ln=copy.deepcopy(enc.block.layer_norm2).float()
    post=copy.deepcopy(enc.vis.post_layernorm).float()
    head=copy.deepcopy(enc.head).float()
    for clone,original in ((blk,enc.block.mlp),(head,enc.head)):
        clone.load_state_dict({k:overlay["tensors"][key[id(v)]] for k,v in original.named_parameters()})
    txt=enc.texts([q["text"] for q in qs]).cuda()
    pt=enc.texts([p["text"] for p in phr]).cuda() if phr else None
    out=[]
    for start,part,shard in region_shards(ds,"validation",shard_size=128):
        check()
        b=[[FULL,*boxes] for boxes in read(shard)["boxes"]]
        base=root(ds);offset=np.cumsum([0]+[len(views) for views in b])
        x,masks,_=region_stream(enc,[base/r["image_path"] for r in part],b,keep_activations=True)
        val=[]
        for i in range(0,len(x),32):
            h=x[i:i+32].cuda().float()
            h=post(h+blk(ln(h)))
            if name=="clip":
                raw=head(h[:,0])
            elif name=="siglip2":
                raw=head(h)
            else:
                raw=head(h,masks[i:i+32].cuda().long())
            val.append(torch.nn.functional.normalize(raw.float(),dim=-1))
        emb=torch.cat(val)
        score=(txt @ emb[offset[:-1]].T).cpu().numpy()
        rescued=0
        if pt is not None:
            lp=(pt@emb.T).cpu().numpy()
            cols=[j for j in range(len(b)) if len(b[j])>1]
            if cols:
                best=np.stack([lp[:,offset[j]+1:offset[j+1]].max(1) for j in cols],axis=1)
                for k,t in enumerate(by_query):
                    if t:
                        score[k,cols]=G_WEIGHT*score[k,cols]+(1-G_WEIGHT)*best[t].mean(0)
                rescued=len(cols)
        out.append(score)
        print("eval",ds,name,start+len(part),"/",len(rows),"locations used",rescued,flush=True)
    sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[1]/"bench"))
    from fit_external import retrieval_ranks, metric
    ranks=retrieval_ranks(np.concatenate(out,axis=1),rows,qs)
    metrics={k:metric(v) for k,v in ranks.items()}
    save(target,dict(ds=ds,model=name,split="validation",test_used=False,images=len(rows),captions=len(qs),
                     seed=proof["seed"],queries_with_region_phrases=sum(bool(x) for x in by_query),
                     metrics=metrics,rank_order={k:[r["rank"] for r in v] for k,v in ranks.items()}))
    print("scores",ds,name,metrics,flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    evaluate(*sys.argv[1:])

