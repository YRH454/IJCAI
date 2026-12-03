"""SigLIP 2 uses the region matches without participating in their generation."""
import torch
from torch.nn import functional as F
from .transfer_data import MODELS, check

class Siglip2Encoder:
    def __init__(self,device="cuda"):
        from transformers import AutoImageProcessor, AutoTokenizer, AutoModel
        check()
        p=str(MODELS/"siglip2")
        self.device=torch.device(device)
        self.model=AutoModel.from_pretrained(p,local_files_only=True,use_safetensors=True).eval().requires_grad_(False)
        self.model.to(device=self.device,dtype=torch.float16 if self.device.type=="cuda" else torch.float32)
        self.proc=AutoImageProcessor.from_pretrained(p,local_files_only=True,use_fast=False)
        self.tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
        self.vis=self.model.vision_model
        self.block=self.vis.encoder.layers[-1]
        self.head=self.vis.head

    @torch.no_grad()
    def encode_images(self,ims):
        check()
        pix=self.proc(images=ims,return_tensors="pt")["pixel_values"].to(self.device,dtype=self.model.dtype)
        buf=[]
        h=self.block.layer_norm2.register_forward_pre_hook(lambda mod,args:buf.append(args[0].detach()))
        try:
            p=self.vis(pixel_values=pix).pooler_output
            x=buf[0]
            return x.cpu().contiguous(),torch.ones(x.shape[:2],dtype=torch.uint8),F.normalize(p.float(),dim=-1).cpu()
        finally:
            h.remove()

    @torch.no_grad()
    def texts(self,lines):
        out=[]
        for i in range(0,len(lines),32):
            check()
            batch=self.tok(lines[i:i+32],padding="max_length",truncation=True,max_length=64,return_tensors="pt")
            p=self.model.get_text_features(**batch.to(self.device))
            out.append(F.normalize(p.float(),dim=-1).cpu())
        return torch.cat(out)

    def enable_training(self):
        self.block.mlp.float().requires_grad_(True)
        self.block.layer_norm2.float()
        self.head.float().requires_grad_(True)
        self.vis.post_layernorm.float()

    def project(self,x,mask):
        x=x.to(self.device,dtype=torch.float32)
        out=self.head(self.vis.post_layernorm(x+self.block.mlp(self.block.layer_norm2(x))))
        return F.normalize(out.float(),dim=-1)

def encoder_for(name):
    if name=="siglip2":
        return Siglip2Encoder()
    from .transfer_encode import Encoder
    return Encoder(name)

