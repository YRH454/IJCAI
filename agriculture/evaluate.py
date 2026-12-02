"""Score a head-only overlay on the fixed agricultural development gallery."""
import argparse
import json
from pathlib import Path
import sys
import torch
from torch.nn.functional import normalize
from common import WORK, sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
from runtime import load_model, seed_all, state_digest
from eval_agriculture import rank_rows, score_ranks


@torch.inference_mode()
def evaluate(weights, out):
    if out.exists():raise FileExistsError(out)
    seed_all(42);torch.set_num_threads(4)
    dev=WORK/"supervised_fraction_20261118_01/validation_frozen_cache"
    p=dev/"frozen_fp32.pt"; meta=json.loads((dev/"metadata.json").read_text(encoding="utf-8"))
    ann=WORK/"searchagriculture11.16/annotations/validation.jsonl"
    if sha256(p)!=meta["payload_sha256"] or sha256(ann)!=meta["annotation_sha256"]:raise ValueError("Dev cache changed")
    cache=torch.load(p,mmap=True,map_location="cpu",weights_only=True)
    model,_,_,names=load_model()
    plan=json.loads((WORK/"IJCAI/main_run_20261201/agriculture_merge_20261202/plan.json").read_text(encoding="utf-8"))
    if state_digest(model.state_dict())!=plan["initial_model_state_sha256"]:raise ValueError("Model changed")
    w=torch.load(weights,map_location="cpu",weights_only=True)
    if set(w["tensors"])!=set(names):raise ValueError("Expected only the global heads and temperature")
    model.load_state_dict(w["tensors"],strict=False);model.eval()
    ids=cache["image_ids"]
    if len(ids)!=len(set(ids)) or len(ids)!=1000:raise ValueError("Unexpected gallery")
    image=torch.cat([normalize(model.vision_model.head(cache["hidden"][i:i+4].cuda(),cache["mask"][i:i+4].cuda()).float(),dim=-1).cpu() for i in range(0,len(ids),4)])
    text=torch.cat([normalize(model.longtext_head(cache["text_pool"][i:i+16].cuda()).float(),dim=-1).cpu() for i in range(0,len(ids),16)])
    scores=(text@image.T*float(model.logit_scale.exp())+float(model.logit_bias)).numpy()
    ranks={"T2I":rank_rows(scores,ids),"I2T":rank_rows(scores.T,[k+"__detailed__en" for k in ids])}
    metrics={k:score_ranks(v) for k,v in ranks.items()}
    with out.open("x",encoding="utf-8") as f: json.dump(dict(split="validation",n=len(ids),seed=w["seed"],arm=w["arm"],weight_sha256=sha256(weights),metrics=metrics,ranks=ranks),f)
    print(metrics)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("weights",type=Path);ap.add_argument("out",type=Path)
    a=ap.parse_args();evaluate(a.weights,a.out)
