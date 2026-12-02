"""Open the agricultural development split only after all 15 fits complete."""
from inputs import HERE,OLD,ROOT,MERGE,SEEDS,ext,torch,DATA,image_prefix,hidden
from eval_agriculture import rank_rows,score_ranks
import numpy as np
import time
F=torch.nn.functional
@torch.inference_mode()
def run():
    proof=ext.read(HERE/"trained.json"); proto=ext.read(HERE/"protocol.json")
    assert proof["protocol"]==ext.sha(HERE/"protocol.json") and proof["status"]=="complete" and len(proof["weights"])==15
    for k,h in proof["weights"].items(): assert ext.sha(HERE/("seed_"+k)/"weights.pt")==h
    _,rt,model,processor,tok,names,_,start=ext.base_model(); assert start==proto["backbone"]
    original={k:model.state_dict()[k].cpu().clone() for k in proto["tail"]}
    leg=ROOT/"supervised_fraction_20261118_01/validation_frozen_cache"; meta=ext.read(leg/"metadata.json")
    ann=DATA/"annotations/validation.jsonl"
    assert meta["annotation_sha256"]==ext.sha(ann) and meta["payload_sha256"]==ext.sha(leg/"frozen_fp32.pt")
    legacy=torch.load(leg/"frozen_fp32.pt",weights_only=True,map_location="cpu",mmap=True)
    old=ext.read(OLD/"evaluation/rankings.json")
    ids=old["gallery_image_ids"]; queries=old["query_ids"]; assert ids==legacy["image_ids"] and len(ids)==1000
    assert set(ids).isdisjoint(proto["images"])
    records={r["image_id"]:r for r in ext.rows(ann)}
    assert set(ids)==set(records)
    p=HERE/"dev_cache.pt"
    if not p.exists():
        pack=image_prefix(model,processor,[records[k] for k in ids],phase="validation")
        pack.update(base=start,annotation=meta["annotation_sha256"])
        ext.save(torch,p,pack,stream=True)
        ext.dump(HERE/"dev_cache.json",dict(sha256=ext.sha(p),base=start,replay_error=pack["replay_error"]))
    assert ext.sha(p)==ext.read(HERE/"dev_cache.json")["sha256"]
    pack=torch.load(p,weights_only=True,map_location="cpu",mmap=True)
    assert pack["base"]==start and pack["annotation"]==meta["annotation_sha256"] and ids==pack["ids"] and torch.equal(pack["mask"],legacy["mask"])
    ranks={};metrics={};parity={}
    for s in SEEDS:
        ranks[str(s)]={};metrics[str(s)]={}
        for arm in ["initial"]+proto["arms"]:
            frozen=arm=="initial"
            ck=(OLD/f"seed_{s}"/MERGE/"trainable.pt") if frozen else HERE/f"seed_{s}"/arm/"weights.pt"
            assert ext.sha(ck)==(proto["initialization"][str(s)] if frozen else proof["weights"][f"{s}/{arm}"])
            payload=torch.load(ck,map_location="cpu",weights_only=True)
            assert payload["seed"]==s and payload["arm"]==(MERGE if frozen else arm)
            overlay=payload["tensors"]
            assert set(overlay)==set(names+(proto["tail"] if arm.startswith("tail") else []))
            model.load_state_dict({**original,**overlay},strict=False)
            image=[];txt=[];err=0
            for a in range(0,1000,4):
                h=hidden(model,pack["x"][a:a+4].cuda())
                if frozen: err=max(err,float((h-legacy["hidden"][a:a+4].cuda()).abs().max()))
                image.append(F.normalize(model.vision_model.head(h,pack["mask"][a:a+4].cuda()).float(),dim=-1).cpu())
            for a in range(0,1000,16):
                txt.append(F.normalize(model.longtext_head(legacy["text_pool"][a:a+16].cuda()).float(),dim=-1).cpu())
            scores=(torch.cat(txt)@torch.cat(image).T*float(model.logit_scale.exp())+float(model.logit_bias)).numpy()
            rs={"T2I":rank_rows(scores,ids),"I2T":rank_rows(scores.T,queries)}
            if frozen:
                prev=old["by_seed"][str(s)][MERGE]
                parity[str(s)]={d:dict(rank_differences=sum(a!=b for a,b in zip(rs[d]["ranks"],prev[d]["ranks"])),
                                       top10_list_differences=sum(a!=b for a,b in zip(rs[d]["top10"],prev[d]["top10"]))) for d in rs}
                parity[str(s)]["max_abs_hidden_error"]=err
            ranks[str(s)][arm]={d:v["ranks"] for d,v in rs.items()}
            metrics[str(s)][arm]={d:score_ranks(v) for d,v in rs.items()}
            print(s,arm,metrics[str(s)][arm],flush=True)
    means={arm:{d:{m:float(np.mean([metrics[str(s)][arm][d][m] for s in SEEDS])) for m in ("R@1","R@5","R@10","MRR")} for d in ("T2I","I2T")} for arm in ["initial"]+proto["arms"]}
    contrasts={"local_when_tuned":{"tail_local":1,"tail_global":-1},"unfreeze_with_local":{"tail_local":1,"heads_local":-1},
              "location":{"tail_local":1,"tail_shifted":-1},"net":{"tail_local":1,"initial":-1},
              "interaction":{"tail_local":1,"tail_global":-1,"heads_local":-1,"heads_global":1},
              "local_when_frozen":{"heads_local":1,"heads_global":-1},"unfreeze_with_global":{"tail_global":1,"heads_global":-1}}
    # Resample the same image index across arms, both directions and seeds. Fixed-gallery intervals, no seed resampling.
    rng=np.random.default_rng(20261202)
    counts=rng.multinomial(1000,np.full(1000,.001),size=10000).astype(np.float32)
    intervals={}
    for name,weights in contrasts.items():
        intervals[name]={}
        for d in ("T2I","I2T"):
            intervals[name][d]={}
            for m in ("R@1","R@5","R@10","MRR"):
                per=[]
                for s in SEEDS:
                    line=np.zeros(1000)
                    for arm,c in weights.items():
                        r=np.asarray(ranks[str(s)][arm][d])
                        line+=c*(1./r if m=="MRR" else (r<=int(m[2:])))
                    per.append(line)
                line=np.mean(per,axis=0);ci=np.quantile(counts@line.astype(np.float32)/1000,[.025,.975]).tolist()
                intervals[name][d][m]=dict(delta=float(line.mean()),ci=ci,seed_deltas=[float(z.mean()) for z in per])
    ext.dump(HERE/"ranks.json",dict(ids=ids,queries=queries,by_seed=ranks))
    ext.dump(HERE/"metrics.json",dict(status="complete",split="development",protocol=proof["protocol"],test_used=False,
             base_parity=parity,means=means,contrasts=intervals,seed_metrics=metrics,rank_sha256=ext.sha(HERE/"ranks.json"),
             paired_query_CI="10000 paired draws of 1000 images, fixed gallery and three fitted seeds; no multiplicity correction"))
if __name__=="__main__":run()
