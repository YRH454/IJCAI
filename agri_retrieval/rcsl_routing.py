"""Candidate-conditioned routing inside RCSL's original robust pseudo-pair loss."""
from dataclasses import dataclass

import torch

from .rcsl_candidates import tokens  # shared caption tokenization
# Keep numbers, colors, attributes and spatial relations as coverage requirements.
FUNCTION = frozenset("a an the is was were are be been being this that these those there it and or of can could seen see shows show image picture photo photograph aerial view".split())


@dataclass(frozen=True)
class Fact:
    region: int
    phrase: int
    words: tuple
    head: str
    whole_anchor: bool


@dataclass(frozen=True)
class Decision:
    status: str
    coverage: float
    global_mass: float
    local_mass: float
    facts: tuple


def occurrences(seq, find):
    if not find:
        return []
    return [i for i in range(len(seq)-len(find)+1) if seq[i:i+len(find)]==find]


def decide(caption, facts):
    required = {i for i,w in enumerate(caption) if w not in FUNCTION}
    covered, positives = set(), []
    conflict = False
    for fact in facts:
        positions = occurrences(caption,fact.words)
        if not positions:
            continue
        # A visible whole-scene anchor can oppose explicit absence. A local
        # rival score or a missing detector response is not image-wide absence.
        neg = [i for i in positions if (i and caption[i-1] in ("no","without"))
               or (i >= 2 and caption[i-2:i] in
                   (("no","visible"),("without","a"),("without","any"),("without","the")))]
        if neg and fact.whole_anchor and len(neg)==len(positions):
            conflict = True
        if len(positions)!=1 or neg:
            continue
        i=positions[0]
        pos=set(range(i,i+len(fact.words))) & required
        if not pos:
            continue
        covered.update(pos)
        positives.append(fact)
    c=len(covered)/max(1,len(required))
    if conflict:
        return Decision("explicit_conflict",c,.50,0.,())
    if not positives:
        return Decision("unknown",0.,1.,0.,())
    if c==1 and len({p.head for p in positives})>=2 and any(p.whole_anchor for p in positives):
        return Decision("covered",c,1.10,0.,())
    fraction=.30*c
    return Decision("partial",c,1.-fraction,fraction,tuple(positives))


def robust_pairs(sim, global_mass=None):
    """The archived RCSL loss with optional weights on the paired residuals.

    No entry is removed from the original denominators. Weights are supplied as
    1 for all labeled diagonals and for unknown pseudo-pairs.
    """
    prob_input=sim/.03
    return .5*sum(((1-z.softmax(1).diag()) if global_mass is None else
                    (1-z.softmax(1).diag())*global_mass).sum()
                   for z in (prob_input,prob_input.T))


def robust_regions(sim, budgets):
    """Spend the diverted pseudo-pair budget on its supported region/fact graph.

    Multiple regions can support the same fact. The sum of correct softmax
    probabilities on each side replaces the original single diagonal.
    """
    if sim.ndim!=2 or sim.shape!=budgets.shape or not sim.numel():
        raise ValueError("need one nonempty region-by-fact budget matrix")
    if not bool((budgets>=0).all() & torch.isfinite(budgets).all()
                 & (budgets.sum(1)>0).all() & (budgets.sum(0)>0).all()):
        raise ValueError("each row and column must carry positive finite evidence")
    logits=sim/.03
    pos=budgets>0
    return .5*sum(((1.-(z.softmax(1)*p).sum(1))*w.sum(1)).sum()
                  for z,p,w in ((logits,pos,budgets),(logits.T,pos.T,budgets.T)))
