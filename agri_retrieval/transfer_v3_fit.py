"""Train SigLIP 2 on V3's verified matches while preserving the V2 training budget."""
import math
from pathlib import Path
import shutil
import sys
import torch

from .transfer_data import OUT, check, load, read, root, save, tensor_save
from . import transfer_v2_fit as fit2
from .transfer_v2_match import region_stream

def reuse_crop_cache(previous):
    def cache(ds,name,enc,inp,pairs):
        source=previous/ds/("features_"+name)
        d=OUT/ds/("features_"+name)
        d.mkdir(parents=True,exist_ok=True)
        lookup={}
        for path in sorted(source.glob("*.pt")):
            check()
            part=load(path)
            for k,(im,box,_phrase) in enumerate(part["keys"]):
                lookup[im,tuple(box)]=(part,k)
        assert lookup, "V2 crop residual cache is required"
        reused=0
        files=[]
        for i in range(0,len(pairs),192):
            check()
            target=d/f"{i:06}.pt"
            chunk=pairs[i:i+192]
            keys=[(p["image_id"],p["box"],p["phrase"]) for p in chunk]
            refs=[lookup.get((im,tuple(box))) for im,box,_ in keys]
            reused+=sum(r is not None for r in refs)
            if target.exists():
                part=load(target)
                assert part["keys"] == keys
                del part
            else:
                misses=[p for p,r in zip(chunk,refs) if r is None]
                if misses:
                    x,mask,_=region_stream(enc,[root(ds)/inp["u"][p["u"]]["image_path"] for p in misses],
                                          [[p["box"]] for p in misses],keep_activations=True)
                x_out=[];m_out=[];j=0
                for r in refs:
                    if r is None:
                        x_out.append(x[j]);m_out.append(mask[j]);j+=1
                    else:
                        prior,k=r
                        x_out.append(prior["x"][k]);m_out.append(prior["mask"][k])
                tensor_save(target,dict(x=torch.stack(x_out),mask=torch.stack(m_out),keys=keys))
            files.append(target)
            if (i//192)%8==0 or i+192>=len(pairs):
                print("V3 crop cache",ds,min(i+192,len(pairs)),"/",len(pairs),"reused",reused,flush=True)
        save(OUT/ds/"reuse.json",dict(previous=reused,new=len(pairs)-reused,pairs=len(pairs)))
        return [load(f) for f in files]
    return cache

def fit(ds,previous):
    check()
    d=OUT/ds
    prior=read(previous/ds/"siglip2_fit.json")
    current=read(d/"mapping.json")
    assert prior["ds"]==ds and prior["seed"]==fit2.SEED and prior["region_weight"]==fit2.LOCAL_WEIGHT
    assert prior["train_manifest"]==current["source"]
    assert prior["steps"]>=math.ceil(current["stats"]["pairs"]/fit2.U_BATCH)
    save(d/"budget.json",dict(model="siglip2",steps=prior["steps"],seed=prior["seed"],
                              previous_pair_count=prior["pairs"],pairs=current["stats"]["pairs"],
                              compared_run_dir=previous.name,local_weight=fit2.LOCAL_WEIGHT))
    fit2.MIN_STEPS=prior["steps"]
    fit2.training_cache=reuse_crop_cache(previous)
    fit2.fit(ds,"siglip2")
    fitted=read(d/"siglip2_fit.json")
    assert fitted["steps"]==prior["steps"] and fitted["seed"]==prior["seed"] and fitted["labels"]==prior["labels"]

def copy_validation_regions(ds,previous):
    src=previous/ds/"validation_regions"
    dst=OUT/ds/"validation_regions"
    dst.mkdir(parents=True,exist_ok=True)
    wanted=sorted(src.glob("*.json"))
    assert wanted
    for f in wanted:
        check()
        target=dst/f.name
        if not target.exists():
            tmp=target.with_suffix(".partial")
            shutil.copyfile(f,tmp)
            tmp.replace(target)
        assert target.read_bytes()==f.read_bytes()

if __name__=="__main__":
    torch.set_num_threads(4)
    ds=sys.argv[2]
    previous=Path(sys.argv[3])
    if sys.argv[1]=="fit":
        fit(ds,previous)
    elif sys.argv[1]=="eval":
        from .transfer_v2_eval import evaluate
        copy_validation_regions(ds,previous)
        evaluate(ds,"siglip2")
    else:
        raise SystemExit("expected fit or eval")

