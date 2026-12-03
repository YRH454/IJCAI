"""Extract literal grammatical alternatives: object head, color modifier, visible activity."""
import sys
from .transfer_data import *
COLORS=set("red green yellow blue black white orange pink purple brown grey gray".split())
def parsed(rows,nlp):
    records={};generic=BLOCK|set("everything anyone nobody everyone anybody picture photograph side sort background foreground center bottom top".split())
    def add(phrase,head,kind,i):
        text=phrase.text.strip()
        k=text.casefold();h=head.text.strip().casefold()
        if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,6}",k) or k in generic:return
        # Keyed by both phrase and its source head to keep ambiguous parses separate.
        records.setdefault((k,h,kind),{}).setdefault(str(i),text)
    for i,doc in enumerate(nlp.pipe([row["text"] for row in rows],batch_size=64)):
        for chunk in doc.noun_chunks:
            h=chunk.root
            if (h.pos_!="NOUN" or h.lemma_.casefold() in generic or len(h.text)<3 or
                any(t.lower_ in ("no","never","not","without") for t in h.sent)):continue
            start=h.i
            while start>chunk.start and doc[start-1].dep_=="compound" and doc[start-1].pos_=="NOUN" and doc[start-1].head.i in range(start,h.i+1):
                start-=1
            head=doc[start:h.i+1]
            if len(head)>4 or set(head.text.lower().split())&generic:continue
            add(head,head,"object",i)
            if start>chunk.start:
                a=doc[start-1]
                if a.lower_ in COLORS and a.dep_=="amod":add(doc[a.i:h.i+1],head,"color",i)
            # A contiguous verb + object may be used, but never carry a donor's subject,
            # identity, count, named place or an untested extra adjective with it.
            v=h.head
            if (h.dep_ in ("dobj","obj") and v.tag_=="VBG" and v.i<start and
                v.lemma_.lower() not in {"have","be","see","show","contain","include","seem","look"} and
                all(t.pos_=="DET" for t in doc[v.i+1:start]) and h.i-v.i<=5):
                add(doc[v.i:h.i+1],head,"activity",i)
    return [dict(text=k,head=h,kind=kind,donors=donors) for (k,h,kind),donors in sorted(records.items())]
if __name__=="__main__":
    import spacy
    nlp=spacy.load("en_core_web_sm",disable=["ner"])
    phase=sys.argv[1]
    for ds in sys.argv[2:]:
        check();d=OUT/ds
        if phase=="train":rows=read(d/"input.json")["l"]
        elif phase=="validation":
            assert all((d/(m+"_fit.json")).exists() for m in MODELS_USED)
            rows=manifests(ds,"validation")["query_rows"]
        else:raise ValueError(phase)
        result=parsed(rows,nlp)
        save(d/(phase+"_phrases.json"),dict(bank=result,spacy=spacy.__version__,model=nlp.meta["version"],ids=[r.get("caption_id") for r in rows]))
        print(ds,phase,len(result),flush=True)
