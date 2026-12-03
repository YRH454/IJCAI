"""Index eligible original spans from every visible training caption (no U captions)."""
from pathlib import Path
import json,os,sys
import spacy
from .transfer_v3_provenance import annotate
from .transfer_v2_evidence import prepare_bank

V=Path(os.environ["REGION_V2"])
O=Path(os.environ["REGION_RUN"])
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def main():
    nlp=spacy.load("en_core_web_sm",disable=["ner"])
    for ds in sys.argv[1:]:
        d=V/ds;dest=O/ds
        rows=read(d/"input.json")["l"]
        parsed=read(d/"train_phrases.json")
        assert parsed["ids"]==[r["caption_id"] for r in rows]
        phrases,_,specs=prepare_bank(parsed["bank"])
        eligible=[p for p,s in zip(phrases,specs) if s["eligible"]]
        tuples={(int(j),span,p["kind"]) for p in eligible for j,span in p["donors"].items()}
        aud=annotate(rows,tuples,nlp=nlp)
        vocab={}; participating=set()
        for p in eligible:
            for k,lit in p["donors"].items():
                j=int(k);a=aud[j,lit]
                if not a["accepted"] or a["specificity"]<.5:continue
                assert lit in rows[j]["text"] and lit.casefold()==p["text"]
                term=vocab.setdefault(p["text"],dict(phrase=p["text"],kind=a["kind"],head=p["head"],donors={}))
                term["donors"][str(j)]=lit
                participating.add(j)
        out=dict(labels_scanned=len(rows),donors_with_elements=len(participating),vocab=list(vocab.values()))
        dest.mkdir(exist_ok=True,parents=True)
        (dest/"elements.json").write_text(json.dumps(out,ensure_ascii=False),encoding="utf8")
        print(ds,len(rows),len(participating),len(vocab),flush=True)
if __name__=="__main__":main()

