"""Train the same retrieval objective on the accepted literal long captions."""
import sys
import torch
from . import scene_set_fit as training
from .transfer_data import OUT,read
def mapped(ds,inp):
    data=read(OUT/ds/"verified_sets.json");target=data["meta"]["target"]
    assert data["meta"]["source"]==inp["source"]
    for q in data["rows"]:
        assert target["lo"]<=q["words"]<=target["hi"] and q["distinct_content"]>=target["content_lo"]
        assert q["caption"]=="; ".join(f["source_span"] for f in q["facts"])+"."
    return data
if __name__=="__main__":
    torch.set_num_threads(4);training.verify=mapped;training.fit(sys.argv[1])
