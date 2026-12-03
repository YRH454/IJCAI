"""CPU-only: literal English phrases/clauses and long-caption targets from visible L."""
import sys,re,json,math,hashlib
from pathlib import Path
from statistics import median
TOKEN=re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
ATTR_GROUPS=("red green yellow blue black white orange pink purple brown gray grey",
             "large small tall short long wide narrow", "dark light bright",
             "circular rectangular square triangular oval round curved straight",
             "wooden metal brick stone concrete", "striped plain patterned")
ATT={w:[z for z in g.split() if z!=w and {z,w}!={"gray","grey"}] for g in ATTR_GROUPS for w in g.split()}
VERBS=("wear carry hold ride play stand sit walk run jump kick throw catch hit pull push cut eat drink climb ski skate surf swim "
       "cross surround border intersect connect lie park float stretch grow cover line face bend crouch lean fly sail kneel hang").split()
PREPS={"on","in","near","beside","under","above","over","below","behind","along","across","through","between","around","with","by","at","next","to"}
BAD=set("not no without never seems appears could may might probably possibly fire department artist laborer "
        "ownership purpose intention someone something several countless many multiple various former other".split())
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def save(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False),encoding="utf8");tmp.replace(p)
def quant(a,f):
    a=sorted(a);v=(len(a)-1)*f;i=int(v);return a[i]+(v-i)*(a[min(i+1,len(a)-1)]-a[i])
def lexical(t):return t.pos_ in {"NOUN","PROPN","ADJ","VERB","ADV","NUM"} and t.lemma_.casefold() not in {"be","have","there","very"}
def make_span(doc,lo,hi,chunks):
    s=doc[lo:hi];ts=list(s)
    if not ts or len(TOKEN.findall(s.text))>22 or not all(t.is_alpha for t in ts):return
    if any(t.lower_ in BAD or t.pos_ in {"NUM","PROPN","PRON","ADV","PART","CCONJ","SCONJ","X"} for t in ts):return
    groups=[c for c in chunks if lo<=c.start and c.end<=hi]
    heads=[c.root for c in groups]
    if hi<len(doc) and (doc[hi].text in {"-","/"} or doc[hi-1].dep_=="compound"):return
    boundary=[t for t in ts if t.head==t or t.head.i<lo or t.head.i>=hi]
    if len(boundary)!=1:return
    if not heads or len(heads)>3 or len({h.lemma_ for h in heads})!=len(heads):return
    if any(any(t.i==h.i for h in heads)==False and t.pos_=="NOUN" and t.dep_!="compound" for t in ts):return
    if any(t.pos_=="DET" and t.lower_ not in {"a","an","the"} for t in ts):return
    attrs=[];actions=[];preps=[];compounds=[]
    for t in ts:
        if t.pos_=="ADJ":
            if t.lower_ not in ATT or t.dep_!="amod" or t.head not in heads:return
            attrs.append([t.lower_,t.head.lemma_.lower(),t.head.lower_])
        elif t.dep_=="compound":
            if t.head not in heads:return
            compounds.append([t.lower_,t.head.lemma_.lower(),doc[t.i:t.head.i+1].text.lower()])
        elif t.pos_=="VERB":
            if t.lemma_.lower() not in VERBS or t.dep_ in {"xcomp","ccomp"}:return
            actions.append(t)
        elif t.pos_=="ADP":
            if t.lower_ not in PREPS:return
            preps.append(t)
        elif t.pos_=="AUX" and t.lemma_!="be":return
    if len(actions)>1 or len(preps)>1 or len(attrs)>3:return
    if preps and len(heads)<2:return
    if not actions and len(heads)>1 and not preps:return
    if actions and (actions[0].i<min(h.i for h in heads) or ts[-1].pos_=="AUX"):return
    if actions:
        v=actions[0];subjects=[x for x in v.children if x.dep_ in {"nsubj","nsubjpass"}]
        if not any(h in subjects or (v.dep_ in {"acl","relcl"} and v.head==h) for h in heads):return
    # A verb's visible arguments cannot be truncated from the donor's sentence.
    if actions and any(c.dep_ in {"dobj","obj","attr","prt","iobj","nsubj","nsubjpass"} and not lo<=c.i<hi for c in actions[0].children):return
    if ts[-1].pos_ not in {"NOUN","VERB"} or ts[0].pos_ not in {"DET","ADJ","NOUN"}:return
    if any(t.pos_ not in {"NOUN","ADJ","DET","ADP","VERB","AUX"} for t in ts):return
    if preps and not any(h.i>preps[0].i for h in heads):return
    return dict(span=s.text,heads=[h.lemma_.lower() for h in heads],surface_heads=[h.lower_ for h in heads],
        anchor_forms=[[h.lower_,h.lemma_.lower()] for h in heads],attrs=attrs,compounds=compounds,
        action=([actions[0].lemma_.lower(),actions[0].text] if actions else None),
        prep=preps[0].lower_ if preps else None,content=[t.lemma_.lower() for t in ts if lexical(t)],
        words=len(TOKEN.findall(s.text)),start=s.start_char,end=s.end_char)
def build(r,ds,nlp):
    parent=r/"cross_region_transfer_v2"/ds;d=r/"scene_length_v1"/ds;inp=read(parent/"input.json");l=inp["l"]
    vocab=[];lens=[];content=[]
    for donor,doc in enumerate(nlp.pipe([q["text"] for q in l],batch_size=64)):
        lens.append(len(TOKEN.findall(doc.text)));content.append(sum(lexical(t) for t in doc))
        cc=list(doc.noun_chunks); iv=set((c.start,c.end) for c in cc)
        # Complete NPs, NP+PP, finite/participial clauses with a visible subject.
        for c in cc:
            for end in [x.end for x in cc if c.end<x.end<=c.start+22]+[t.i+1 for t in doc[c.end:c.start+18] if t.pos_=="VERB"]:
                if any(doc[j].is_punct for j in range(c.start,end)):continue
                iv.add((c.start,end))
        for a,b in sorted(iv):
            z=make_span(doc,a,b,cc)
            if z:
                assert l[donor]["text"][z["start"]:z["end"]]==z["span"]
                vocab.append(dict(**z,donor=donor,source_image=l[donor]["image_id"],source_caption=l[donor]["caption_id"]))
    target=dict(lo=math.ceil(quant(lens,.25)),mid=median(lens),hi=math.floor(quant(lens,.75)),
                content_lo=math.ceil(quant(content,.25)),content_mid=median(content))
    save(d/"bank.json",dict(ds=ds,source=inp["source"],labels=len(l),target=target,records=vocab,
        length_mean=sum(lens)/len(lens),content_mean=sum(content)/len(content),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(ds,target,len(vocab),sum(bool(z["action"]) for z in vocab),flush=True)
if __name__=="__main__":
    import spacy
    nlp=spacy.load("en_core_web_sm",disable=["ner"]);r=Path(sys.argv[1])
    for ds in sys.argv[2:]:build(r,ds,nlp)
