"""Genuine RGB crops and residuals just before the last visual FFN on two image encoders."""
import argparse
import torch, torch.nn.functional as F
from PIL import Image, ImageOps
from .transfer_data import BOX, OUT, MODELS, root, pixelbox, check, read, load, save, tensor_save

class Encoder:
    def __init__(self,name):
        check()
        from transformers import AutoModelForCausalLM, AutoImageProcessor, AutoTokenizer, CLIPModel
        self.name=name; path=MODELS/name
        cls=CLIPModel if name=="clip" else AutoModelForCausalLM
        args={} if name=="clip" else {"trust_remote_code":True}
        self.model=cls.from_pretrained(str(path),local_files_only=True,**args).eval().requires_grad_(False)
        self.model.half().cuda()
        self.proc=AutoImageProcessor.from_pretrained(str(path),local_files_only=True,use_fast=False)
        self.tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        self.vis=self.model.vision_model
        self.block=self.vis.encoder.layers[-1]
        self.head=self.model.visual_projection if name=="clip" else self.vis.head
    @torch.no_grad()
    def encode_images(self,ims):
        check()
        if self.name=="clip":
            ims=[ImageOps.pad(i,(224,224),method=Image.Resampling.BICUBIC,color=(123,117,104)) for i in ims]
        opts={} if self.name=="clip" else {"max_num_patches":256}
        b=self.proc(images=ims,return_tensors="pt",**opts)
        v=b["pixel_values"].cuda().half(); buf=[]
        h=self.block.layer_norm2.register_forward_pre_hook(lambda mod,args:buf.append(args[0].detach()))
        try:
            if self.name=="clip":
                full=self.vis(pixel_values=v); pooled=self.model.visual_projection(full.pooler_output)
                x=buf[0][:,:1];mask=torch.ones(x.shape[:2],dtype=torch.long)
            else:
                mask=b["pixel_attention_mask"];full=self.vis(pixel_values=v,attention_mask=mask.cuda(),spatial_shapes=b["spatial_shapes"].cuda())
                x=buf[0];pooled=full.pooler_output
        finally:h.remove()
        return x.cpu().contiguous(),mask.byte().cpu(),F.normalize(pooled.float(),dim=-1).cpu()
    @torch.no_grad()
    def texts(self,texts):
        result=[]
        for i in range(0,len(texts),16):
            check();tb=self.tok([s.lower() for s in texts[i:i+16]],padding="max_length",truncation=True,
                                max_length=77 if self.name=="clip" else 196,return_tensors="pt").to("cuda")
            if self.name=="clip":
                t=self.model.text_model(**tb).pooler_output;t=self.model.text_projection(t)
            else:
                t=self.model.text_model(**tb,walk_type="long").pooler_output;t=self.model.longtext_head(t)
            result.append(F.normalize(t.float(),dim=-1).cpu())
        return torch.cat(result)
    def enable_training(self):
        self.block.mlp.float().requires_grad_(True)
        self.block.layer_norm2.float()
        self.head.float().requires_grad_(True)
        self.vis.post_layernorm.float()
    def project(self,x,mask):
        x=x.cuda().float(); z=self.vis.post_layernorm(x+self.block.mlp(self.block.layer_norm2(x)))
        output=self.head(z[:,0]) if self.name=="clip" else self.head(z,mask.cuda().long())
        return F.normalize(output.float(),dim=-1)

def img_rows(encoder,base,index,phase):
    # Write directly to a CPU array so the region pool never accumulates on the GPU.
    x=mask=vis=None
    for i in range(0,len(index),6):
        check();ims=[]
        for row,b in index[i:i+6]:
            with Image.open(base/row["image_path"]) as src:
                im=src.convert("RGB"); im=im if b==0 else im.crop(pixelbox(im.size,BOX[b]))
            ims.append(im)
        try: xx,mm,vv=encoder.encode_images(ims)
        finally:
            for im in ims:im.close()
        if x is None:
            x=torch.empty((len(index),*xx.shape[1:]),dtype=xx.dtype);mask=torch.empty((len(index),*mm.shape[1:]),dtype=mm.dtype)
            vis=torch.empty((len(index),vv.shape[1]),dtype=torch.float32)
        end=i+len(xx);x[i:end]=xx;mask[i:end]=mm;vis[i:end]=vv
        if end%600==0 or end==len(index):print(phase,end,"/",len(index),flush=True)
    assert torch.isfinite(vis).all() and torch.isfinite(x.flatten(1).amax(1)).all()
    return dict(x=x,mask=mask,vis=vis)

def build(ds,name):
    d=OUT/ds;inp=read(d/"input.json");target=d/(name+"_train.pt")
    if target.exists(): return
    enc=Encoder(name);l=inp["l"];u=inp["u"]
    pack=img_rows(enc,root(ds),[(r,0) for r in l]+[(r,b) for r in u for b in range(len(BOX))],ds+"/"+name)
    pack["text_l"]=enc.texts([r["text"] for r in l])
    pack["text_bank"]=enc.texts([r["text"] for r in inp["bank"]])
    pack["source"]=inp["source"];pack["l_ids"]=[r["image_id"] for r in l];pack["u_ids"]=[r["image_id"] for r in u]
    tensor_save(target,pack)
    print("train features ready",ds,name,flush=True)
if __name__=="__main__":
    import sys
    torch.set_num_threads(4)
    for ds in sys.argv[2:]:build(ds,sys.argv[1])
