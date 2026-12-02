"""Compare a frozen box assignment to its within-image permutation, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .regions import assignment_margin, last_hidden, region_vectors


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


@torch.inference_mode()
def run(plan_path, output, device="cpu"):
    from transformers import AutoModelForCausalLM
    p = json.loads(Path(plan_path).read_text(encoding="utf-8-sig"))
    if Path(output).exists():
        raise FileExistsError(output)
    if sha(p["cache"]) != p["cache_sha256"]:
        raise ValueError("Incorrect prefix cache")
    t = torch.load(p["cache"], mmap=True, map_location="cpu", weights_only=True)
    facts = t["facts"]
    excluded = set(p["excluded_ids"])
    eligible = {}
    for j, f in enumerate(facts):
        if t["ids"][f["owner"]] not in excluded:
            eligible.setdefault(f["owner"], []).append(j)
    pairs = []
    for i, ii in eligible.items():
        if len(ii) != 2:
            continue
        a,b = [facts[j] for j in ii]
        x,y = set(a["pos"]),set(b["pos"])
        if (not x or not y or a["span"].strip().casefold()==b["span"].strip().casefold()
            or len(x & y)/len(x | y)>p["max_patch_iou"]):
            continue
        pairs.append((i,*ii))
    if not pairs:
        raise ValueError("No eligible pairs; do not relax the threshold after reading scores")
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(p["model"],trust_remote_code=True,
              local_files_only=True).float().eval().to(device)
    base=model.state_dict()
    keys={k for k in base if k.startswith(("vision_model.head.", "longtext_head.",
          f"vision_model.encoder.layers.{len(model.vision_model.encoder.layers)-1}.mlp.")) or k=="logit_scale"}
    original={k:base[k].cpu().clone() for k in keys}
    ranks={}; audit={}
    for seed,arms in p["overlays"].items():
        ranks[seed]={}
        for arm,ref in arms.items():
            if sha(ref["path"])!=ref["sha256"]: raise ValueError("Checkpoint hash mismatch")
            w=torch.load(ref["path"],map_location="cpu",weights_only=True)
            if str(w["seed"])!=seed or w["arm"]!=ref["arm"] or not set(w["tensors"])<=keys:
                raise ValueError("Overlay does not match declared run")
            model.load_state_dict({**original,**w["tensors"]},strict=False)
            arr=[]
            for start in range(0,len(pairs),4):
                batch=pairs[start:start+4]; ids=[i for i,_,_ in batch]
                fj=[j for _,a,b in batch for j in (a,b)]
                valid=t["mask"][ids].repeat_interleave(2,0)
                masks=torch.zeros_like(valid)
                for row,j in enumerate(fj): masks[row,facts[j]["pos"]]=1
                if not (masks<=valid).all(): raise ValueError("Box includes padding")
                x=last_hidden(model,t["x"][ids].to(device)).repeat_interleave(2,0)
                im=region_vectors(model,x,masks.to(device)).reshape(len(batch),2,-1)
                txt=t["text"][[len(t["ids"])+j for j in fj]].to(device)
                txt=F.normalize(model.longtext_head(txt).float(),dim=-1).reshape(len(batch),2,-1)
                arr.extend(assignment_margin(im,txt).cpu().tolist())
            if not np.isfinite(arr).all(): raise ValueError("Nonfinite similarities")
            ranks[seed][arm]=arr
            print(seed,arm,len(arr),float(np.mean(np.array(arr)>0)),flush=True)
    def wins(x):
        return (x>0).astype(float)+.5*(x==0)
    def arm_values(a):
        return np.asarray([d[a] for d in ranks.values()])
    size=len(pairs); rng=np.random.default_rng(42)
    ii=rng.integers(size,size=(10000,size))
    for arm in next(iter(ranks.values())):
        m=arm_values(arm); v=wins(m).mean(axis=0)
        diff=v-wins(arm_values(p["comparison"])).mean(axis=0)
        audit[arm]=dict(correct_fraction=float(v.mean()),mean_margin=float(m.mean()),
             delta_vs_reference=float(diff.mean()),paired_query_ci=np.quantile(diff[ii].mean(axis=1),[.025,.975]).tolist())
    out=dict(protocol_sha256=sha(plan_path),images=size,summary=audit,ids=[t["ids"][i] for i,*_ in pairs],margins=ranks)
    with open(output,"x",encoding="utf-8") as fh: json.dump(out,fh,indent=2,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("plan"); ap.add_argument("output")
    ap.add_argument("--device",default="cpu"); args=ap.parse_args();run(args.plan,args.output,args.device)
