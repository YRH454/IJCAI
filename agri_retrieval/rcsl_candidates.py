"""Conservative, candidate-specific evidence scoring for near-tied RCSL pairs."""
from dataclasses import dataclass
import math
import re

TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+")
K=5
NEAR=.020
ADVANTAGE=.24
GAP_COST=8.
AXIS={("left","of"):"left",("right","of"):"right",("above",):"above",("below",):"below"}
ADJACENCY={("near",):"near",("beside",):"near",("next","to"):"near",("adjacent","to"):"near"}
NEG={"no","not","without","neither","never"}
OPTIONAL={"a","an","the","is","are","was","were","lies","lie","sits","sit","stands","stand","just","directly"}

def tokens(text):
    return tuple(TOKEN.findall(text.casefold()))

@dataclass(frozen=True)
class Span:
    atom: int
    head: str
    low: int
    high: int

@dataclass(frozen=True)
class Caption:
    atoms: tuple
    relations: tuple

@dataclass(frozen=True)
class Local:
    box: tuple
    confidence: float

@dataclass(frozen=True)
class Verdict:
    claims: dict
    total: float

    @property
    def support(self):
        return sum(self.claims.values())

    @property
    def fraction(self):
        return self.support / self.total if self.total else 0.

def find_literal(text, phrases, *, adjacency=False):
    """Map licensed literal spans to their positions and retain refinements."""
    directions = {**AXIS, **ADJACENCY} if adjacency else AXIS
    seq=tokens(text)
    if NEG & set(seq):
        return Caption((),())
    cand=[]
    for index,words,head in phrases:
        for i in range(len(seq)-len(words)+1):
            if seq[i:i+len(words)]==words:
                cand.append(Span(index,head,i,i+len(words)))
    kept,span_keys,used=[],set(),set()
    for a in sorted(cand,key=lambda x:(x.low-x.high,x.low,x.atom)):
        pos=set(range(a.low,a.high))
        if a.head not in used and not (span_keys&pos):
            kept.append(a);span_keys|=pos;used.add(a.head)
    kept.sort(key=lambda a:a.low)
    rel=[]
    for a,b in zip(kept,kept[1:]):
        bridge=tuple(x for x in seq[a.high:b.low] if x not in OPTIONAL)
        if bridge in directions:
            rel.append((a.atom,b.atom,directions[bridge]))
    return Caption(tuple(x.atom for x in kept),tuple(rel))

def relation_holds(kind,a,b):
    if kind=="near":
        ax,ay=(a[0]+a[2])/2,(a[1]+a[3])/2
        bx,by=(b[0]+b[2])/2,(b[1]+b[3])/2
        aa=(a[2]-a[0])*(a[3]-a[1]); ab=(b[2]-b[0])*(b[3]-b[1])
        ix=max(0.,min(a[2],b[2])-max(a[0],b[0]))
        iy=max(0.,min(a[3],b[3])-max(a[1],b[1]))
        gx=max(0.,max(a[0],b[0])-min(a[2],b[2]))
        gy=max(0.,max(a[1],b[1])-min(a[3],b[3]))
        distance=math.hypot(ax-bx,ay-by)
        return (min(aa,ab)>0 and max(aa,ab)<=.38 and ix*iy/min(aa,ab)<=.15
                and .08<=distance<=.33 and math.hypot(gx,gy)<=.09)
    if kind in ("right","below"):
        a,b=b,a
    axis=0 if kind in ("left","right") else 1
    other=1-axis
    overlap=max(0.,min(a[other+2],b[other+2])-max(a[other],b[other]))
    scale=min(a[other+2]-a[other],b[other+2]-b[other])
    return b[axis]-a[axis+2]>=.035 and overlap>=.20*scale

def verdict(caption, evidence, keys, weights, *, adjacency=False):
    claims={}
    total=sum(weights[i] for i in caption.atoms)
    for i in caption.atoms:
        if i in evidence:
            key=keys[i]
            q=evidence[i].confidence*weights[i]
            claims[key]=max(claims.get(key,0.),q)
    for a,b,r in caption.relations:
        if r == "near" and not adjacency:
            continue
        q=.7*min(weights[a],weights[b])
        total+=q
        if (a in evidence and b in evidence
                and (not adjacency or min(evidence[a].confidence,evidence[b].confidence)>=.65)
                and relation_holds(r,evidence[a].box,evidence[b].box)):
            # Canonicalize inverse phrasing, e.g. A left of B == B right of A.
            key=(r,keys[a],keys[b]) if r in ("left","above") else (
                "left" if r=="right" else "above",keys[b],keys[a])
            if r=="near":
                k1,k2=sorted((keys[a],keys[b]))
                key=("near",k1,k2)
            claims[key]=q*min(evidence[a].confidence,evidence[b].confidence)
    return Verdict(claims,total)

def choose(shortlist, support, near=NEAR):
    """Return selected index and audit: absent evidence never overturns top one."""
    top,s0=shortlist[0]
    a=support(top)
    best=top
    maxscore=ADVANTAGE
    proof=None
    for idx,s in shortlist[1:]:
        gap=max(0.,s0-s)
        if idx==top or gap>near+1e-7:
            continue
        b=support(idx)
        # A replacement needs an grounded claim absent from the original support set.
        new=set(b.claims)-set(a.claims)
        if not new or b.support<=a.support:
            continue
        gain=.65*(b.support-a.support)+.35*(b.fraction-a.fraction)-GAP_COST*gap
        if not math.isfinite(gain):
            raise ValueError("nonfinite reranking gain")
        if gain>maxscore:
            best,maxscore=idx,gain
            proof=(gap,gain,len(new),a.support,b.support)
    return best,proof
