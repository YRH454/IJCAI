"""Legal agricultural train pairs and exact FG-CLIP2 last-MLP inputs."""
from pathlib import Path
import os, sys
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bench"))
import fit_external as ext
from PIL import Image
import torch
ROOT = Path(os.environ["AGRI_WORKSPACE"]).resolve(strict=True)
OLD = ROOT/"IJCAI"/"main_run_20261201"/"agriculture_merge_20261202"
DATA = ROOT / "searchagriculture11.16"
SUB = ROOT / "anchor_contrast_20261121_01/subset"
REG = SUB.parent / "strict_local_20261122/region_binding15_input/pairs.jsonl"
MERGE = "ours_3695_merged"
SEEDS = ext.SEEDS
def training():
    plan=ext.read(OLD/"plan.json"); allrows=ext.rows(OLD/"training_rows.jsonl")
    assert ext.sha(OLD/"training_rows.jsonl")==plan["training_manifest_sha256"]
    pool={allrows[i]["image_id"]:allrows[i] for batches in plan["old_sequence"]+plan["new_sequences"][MERGE] for batch in batches for i in batch}
    l=ext.rows(SUB/"L.jsonl"); u0={r["image_id"]:r for r in ext.rows(SUB/"U.jsonl")}
    reg=[r for r in ext.rows(REG) if r["complete_image_patch_eligible"]]
    assert len(pool)==3695 and len(l)==732 and len(reg)==459 and sum(len(r["facts"]) for r in reg)==626
    ids=[r["image_id"] for r in l+reg]
    assert len(set(ids))==1191 and set(pool)<=set(u0) and not set(ids[:732])&set(u0)
    u=[]
    for r in reg:
        k=r["image_id"]; p=pool[k]
        assert p["image"]==r["image"]==u0[k]["image"] and ext.sha(DATA/r["image"])==r["source_image_sha256"]
        u.append(p)
    raw_text=[r["captions"]["detailed"]["en"] for r in l]+[r["caption"] for r in u]
    facts=[]
    for j,r in enumerate(reg):
        for f in r["facts"]:
            a,b=f["positive_patch_indices"],f["control_patch_indices"]
            assert len(a)==len(set(a))==len(set(b))==len(b)>0 and max(a+b)<r["valid_patch_count"] and min(a+b)>=0
            facts.append(dict(owner=732+j,span=f["span"],pos=a,shift=b))
    return l+u,raw_text,facts,reg

def hidden(model,x):
    block=model.vision_model.encoder.layers[-1]
    return model.vision_model.post_layernorm(x + block.mlp(block.layer_norm2(x)))

@torch.no_grad()
def image_prefix(model,processor,rows,*,phase):
    # FP32, same batch size as the original agricultural validation encoder.
    mask=torch.empty(len(rows),256,dtype=torch.long)
    x=torch.empty(len(rows),256,768,dtype=torch.float32)
    grids=[]; captured=[]; error=0.
    block=model.vision_model.encoder.layers[-1]
    for i in range(0,len(rows),4):
        ims=[]
        for r in rows[i:i+4]:
            with Image.open(DATA/r["image"]) as src: ims.append(src.convert("RGB"))
        try: batch=processor(images=ims,max_num_patches=256,return_tensors="pt").to("cuda")
        finally:
            for im in ims: im.close()
        m=batch["pixel_attention_mask"]
        h=block.layer_norm2.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try: out=model.vision_model(pixel_values=batch["pixel_values"],attention_mask=m,spatial_shapes=batch["spatial_shapes"])
        finally: h.remove()
        assert len(captured)==1
        feat=captured.pop()
        if i==0 or i+4>=len(rows):
            replay=hidden(model,feat)
            error=max(error,float((replay-out.last_hidden_state).abs().max()),
                      float((model.vision_model.head(replay,m)-out.pooler_output).abs().max()))
            assert error<1e-6,(phase,error)
        x[i:i+len(ims)]=feat.cpu();mask[i:i+len(ims)]=m.cpu()
        grids.extend(batch["spatial_shapes"].cpu().tolist())
        if (i+4)%200==0: print(phase,"image",i+4,"/",len(rows),flush=True)
    assert torch.isfinite(x).all()
    return dict(x=x,mask=mask,grids=grids,ids=[r["image_id"] for r in rows],replay_error=error)

def build_train(base):
    torch,rt,model,processor,tok,_,_,start=base
    rt.protect_raw_annotations()
    rows,raw,facts,reg=training()
    pack=image_prefix(model,processor,rows,phase="train")
    for i,r in enumerate(reg,732):
        m=pack["mask"][i].bool()
        assert pack["grids"][i]==r["patch_grid_hw"] and int(m.sum())==r["valid_patch_count"]
        assert m[:int(m.sum())].all() and not m[int(m.sum()):].any()
    texts=raw+[f["span"] for f in facts]
    tp,lengths,_=ext.encode_text_prefix(texts,model,tok,torch,batch_size=16)
    canonical=[ext.canonical(t) for t in texts]
    sign={s:i for i,s in enumerate(sorted(set(canonical)))}
    pack.update(text=tp,sign=torch.tensor([sign[s] for s in canonical]),facts=facts,
                weights=torch.tensor([1.]*732+[r["weight"] for r in rows[732:]]),base=start)
    path=HERE/"train_cache.pt"; ext.save(torch,path,pack,stream=True)
    ext.dump(HERE/"train_cache.json",dict(sha256=ext.sha(path),base=start,facts=len(facts),
             unique_spans=len(set(canonical[len(raw):])),max_tokens=max(lengths),replay_error=pack["replay_error"],
             source_hashes={str(p.name):ext.sha(p) for p in (REG,SUB/"L.jsonl",SUB/"U.jsonl",OLD/"training_rows.jsonl")}))
    print("training prefixes complete",flush=True)
if __name__=="__main__": build_train(ext.base_model())
