"""Train-only, literal provenance checks on saved V2 regional candidates.

This module checks the donor text; it cannot establish what the target crop
shows. Scored visual evidence from V2 remains a separate requirement.
"""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import re


# A bare discourse/abstract label cannot anchor a local retrieval region.
BARE_UNINFORMATIVE = frozenset("""
    ground land area space side background foreground picture image photo object
    thing spot part place way scene view portion shape point edge patch piece
    instance section activity action feature item corner nature design scale
    surface color texture context landscape environment construction condition
    discussion conversation enjoyment memory performance presentation event
    temperature shade shadow blur distance situation position time unit
    arrangement element stretch gathering
""".split())
# These can be visible but frequently occur in unrelated images. Keep them
# eligible; the cross-image selection should decide if they discriminate.
COMMON_VISIBLE = frozenset("""
    building house wall road street sidewalk pavement tree tree line vegetation
    grass sky roof floor window water lawn people person man woman child crowd
    face hand arm leg head hair fence bench river forest field path car
""".split())
HUMANS = frozenset("""
    person people man men woman women girl boy baby infant child children
    pedestrian worker construction worker rider runner athlete player
    dancer snowboarder skier tourist student passenger shopper artist adult
    group female male gentleman lady teen teenager parent family crowd
""".split())
ANIMATES = HUMANS | frozenset("""
    dog puppy canine animal cat kitten bird horse pony rabbit sheep goat cow
    bull duck pig bear squirrel deer dolphin doggie rooster toddler cyclist
    bicyclist skateboarder surfer lady gentlemen guy someone
""".split())
MOVING_OBJECTS = frozenset("bus truck vehicle train motorcycle bicycle car boat ship plane airplane aircraft kite".split())
INFRASTRUCTURE = frozenset("road highway lane street railway track path line river runway rail".split())
ANIMATE_FINITE = frozenset("""
    walks runs trots gallops dances jumps hops leaps rides sits stands bends
    reclines crosses paddles skis skates swims surfs crawls jogs races
    climbs turns flies falls spins sleeps smiles talks laughs sings watches
    looks sees eats drinks holds grabs wears carries reaches pulls pushes
    licks bites chases catches fetches plays throws kicks hits moves
    approaches performs attempts begins prepares works opens arrives
    departs appears gathers meets shakes drops balances poses kneels
""".split())
VEHICLE_FINITE = frozenset("""
    moves drives turns passes approaches crosses flies sails floats
    departs arrives rolls parks stops starts lands travels passes accelerates
""".split())
INFRA_FINITE = frozenset("intersects traverses connects crosses runs surrounds borders bisects meets branches merges".split())
FINITE_ONLY = frozenset("intersects traverses bisects photoed depicted".split())
COLORS = frozenset("red green yellow blue black white orange pink purple brown grey gray".split())
ROLE_OR_USE = {
    "class": {"school", "college", "kindergarten", "university", "dance"},
    "building": {"school", "teaching", "hospital", "government", "administration", "office", "business", "military", "terminal", "factory", "university"},
    "facility": {"school", "teaching", "hospital", "government", "military", "factory", "terminal", "business", "university"},
    "road": {"airport", "factory", "campus", "hospital", "government", "military", "school"},
    "room": {"school", "office", "medical", "administration", "government"},
    "complex": {"industrial", "military", "medical", "government", "factory", "airport"},
    "ground": {"training", "military", "construction"},
    "tank": {"oil", "fuel", "liquid", "chemical", "diesel", "petroleum", "waste", "gas", "water"},
    "container": {"oil", "fuel", "water", "liquid", "chemical", "diesel", "petroleum", "waste", "gas", "food"},
    "pipe": {"oil", "fuel", "water", "liquid", "chemical", "diesel", "petroleum", "waste", "gas"},
    "store": {"war", "military", "government"},
}
ATTACHED_PARTS = frozenset("roof door window floor wall top side front canopy".split())
BUILT_HEADS = frozenset("church building house hall stadium tower block temple station shed home complex".split())
NONVISUAL_ACTIONS = frozenset("""
    prepare plan expect remember need want intend enjoy advertise await
    organize consider wait guess hope pose seem appear think admire view
    watch see observe see notice discuss demonstrate present
""".split())
ACTIONS_MISSING_RELATION = frozenset("put place insert set lay deposit hide remove".split())
ACTION_GENERIC_HEADS = frozenset("performance presentation display task action event routine speech activity operation job preparation process".split())
# Conventional names can look like VBG + object when parsed in captions.
NOMINAL_ING = frozenset({
    "running track", "running tracks", "running shoe", "running shoes",
    "swimming pool", "swimming pools", "parking space", "parking spaces",
    "parking area", "parking lot", "parking lots", "parking apron",
    "walking path", "walking stick", "walking sticks", "dining table",
    "washing machine", "reading glasses", "landing strip", "landing strips",
    "fishing rod", "fishing rods", "fishing boat", "fishing boats",
})
CONTEXT_COMPOUNDS = frozenset({"street shop", "street market", "roadside store", "shopping district", "railway station", "train station", "city center"})
HUMAN_COLOR_HOMONYMS = frozenset({"orange peel", "orange tree", "orange trees", "black bear", "black bears", "green tea"})
SUFFIX = re.compile(r"[A-Za-z]+(?:[ -][A-Za-z]+){0,6}\Z")


def singular(word):
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3]+"y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss","us","is")):
        return word[:-1]
    return word


def _exact_occurrences(doc, literal):
    """Require a token boundary for every borrowed substring."""
    for hit in re.finditer(r"(?<![\w-])"+re.escape(literal)+r"(?![\w-])", doc.text):
        span = doc.char_span(hit.start(), hit.end(), alignment_mode="strict")
        if span is not None:
            yield span


def _record(ok, kind, reason, head="", specificity=0., needs_context=False, span=None):
    return dict(accepted=ok,kind=kind,reason=reason,head=head,specificity=specificity,
                needs_context=needs_context, start=span.start_char if span is not None else None)


def _finite_clause(w):
    if len(w)<2:
        return w[-1] in FINITE_ONLY
    sub=singular(w[-2])
    if w[-1] in FINITE_ONLY:
        return True
    if sub in ANIMATES and w[-1] in ANIMATE_FINITE:
        return True
    if sub in MOVING_OBJECTS and w[-1] in VEHICLE_FINITE:
        return True
    if sub in INFRASTRUCTURE and w[-1] in INFRA_FINITE:
        return True
    return False


def _classify(span, literal, kind):
    w=literal.casefold().split()
    t=literal.casefold()
    last=span[-1]
    noun=singular(w[-1])
    mods=set(w[:-1])
    if any(tok.dep_=="neg" for tok in span) or any(tok.lower_ in {"not","without","no","never"} for tok in span.root.sent):
        return _record(False,kind,"negated_caption",noun,span=span)
    if t in NOMINAL_ING:
        return _record(True,"object","lexicalized_object",noun,.95,span=span)
    if _finite_clause(w):
        return _record(False,kind,"finite_clause_not_object",noun,span=span)
    if noun in ROLE_OR_USE and mods & ROLE_OR_USE[noun]:
        return _record(False,kind,"use_or_contents_unobservable",noun,span=span)
    if len(w)>=2 and w[-2] in ATTACHED_PARTS and noun in BUILT_HEADS:
        return _record(False,kind,"truncated_modifier_attachment",noun,span=span)
    if len(w)>=2 and w[0] in COLORS and noun in HUMANS and t not in HUMAN_COLOR_HOMONYMS:
        return _record(False,kind,"person_color_not_a_visual_attribute",noun,span=span)
    if kind=="activity":
        verb=span[0]
        if verb.tag_!="VBG" or verb.pos_!="VERB" or last.pos_ not in {"NOUN","PROPN"} or last.head.i!=verb.i or last.dep_ not in {"dobj","obj"}:
            return _record(False,kind,"invalid_action_object_span",noun,span=span)
        if verb.lemma_ in NONVISUAL_ACTIONS or noun in ACTION_GENERIC_HEADS:
            return _record(False,kind,"abstract_or_intent_action",noun,span=span)
        if verb.lemma_ in ACTIONS_MISSING_RELATION:
            return _record(False,kind,"action_missing_required_relation",noun,span=span)
        if noun in {"somebody","some","something","one"}:
            return _record(False,kind,"action_with_unspecified_object",noun,span=span)
        return _record(True,kind,"localized_action_object",noun,.90,True,span)
    if len(w)==1 and noun in BARE_UNINFORMATIVE:
        return _record(False,kind,"uninformative_bare_head",noun,span=span)
    if any(tok.pos_ in {"VERB","AUX"} and tok.tag_ not in {"VBG","VBN"} for tok in span) or last.pos_ not in {"NOUN","PROPN"}:
        # A handful of common remote-sensing uses are adjectival in the donor
        # dialect; we do not accept an adjective as a local instance.
        return _record(False,kind,"span_not_nominal",noun,span=span)
    if kind=="color" and (len(w)<2 or w[0] not in COLORS):
        return _record(False,kind,"unattached_color",noun,span=span)
    if t in CONTEXT_COMPOUNDS:
        return _record(True,kind,"region_needs_scene_context",noun,.60,True,span)
    if noun in BARE_UNINFORMATIVE:
        # Examples: a green space, aerial landscape, lawn patch. They may be
        # visible but should not beat a concrete object solely on confidence.
        return _record(True,kind,"broad_descriptive_phrase",noun,.45,span=span)
    if len(w)==1 and noun in COMMON_VISIBLE:
        return _record(True,kind,"common_visible_object",noun,.62,span=span)
    return _record(True,kind,"specific_visible_object",noun,1.,span=span)


def annotate(labeled_rows,unique_spans,nlp=None):
    """Return a verdict per (donor index, original substring).

    Entries in unique_spans are (donor, source_span[, kind]). If the kind is
    omitted, infer an attached color only; use saved V2 kind for activity.
    An inconsistent kind for the same occurrence is treated as invalid.
    """
    requested={}
    for key in unique_spans:
        if len(key) not in (2,3):
            raise ValueError("expected (donor, source_span[, kind])")
        j,lit=int(key[0]),str(key[1])
        if not 0<=j<len(labeled_rows):
            raise ValueError(f"donor {j} falls outside labeled manifest")
        kind=str(key[2]) if len(key)==3 else ("color" if " " in lit and lit.split()[0].casefold() in COLORS else "object")
        if kind not in ("object","color","activity"):
            raise ValueError(f"unexpected kind {kind}")
        requested.setdefault((j,lit),set()).add(kind)
    if not requested:
        return {}
    if nlp is None:
        import spacy
        nlp=spacy.load("en_core_web_sm",disable=["ner"])
    ids=sorted({p[0] for p in requested})
    docs=dict(zip(ids,nlp.pipe([labeled_rows[i]["text"] for i in ids],batch_size=64)))
    out={}
    for (j,lit),kinds in sorted(requested.items()):
        kind=next(iter(kinds)) if len(kinds)==1 else "unknown"
        if kind=="unknown":
            rec=_record(False,kind,"conflicting_phrase_kind")
        elif not SUFFIX.fullmatch(lit):
            rec=_record(False,kind,"invalid_literal_span")
        else:
            verdicts=[_classify(span,lit,kind) for span in _exact_occurrences(docs[j],lit)]
            # A valid occurrence may survive a second occurrence mis-tagged by
            # the parser (e.g. repeated "skateboarder"). Actual conflicting
            # meanings are ambiguous. Retain the original character offset.
            if not verdicts:
                rec=_record(False,kind,"not_literal_token_span")
            elif len({(v["accepted"],v["kind"],v["reason"]) for v in verdicts})>1:
                okay=[v for v in verdicts if v["accepted"]]
                if okay and all(v["accepted"] or v["reason"]=="span_not_nominal" for v in verdicts):
                    rec=dict(min(okay,key=lambda v:(v["specificity"],v["start"])),
                             reason="verified_occurrence_of_repeated_span")
                else:
                    rec=_record(False,kind,"ambiguous_repeated_span")
            else:
                rec=verdicts[0]
        out[j,lit]=rec
    return out


def read_provenance(path):
    """Load one CLI ledger as a dictionary keyed by donor and source span."""
    doc=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {(r["donor"],r["source_span"]):r for r in doc["records"]}


def _read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="V2 run directory")
    parser.add_argument("dataset",choices=("flickr30k","rsitmd","rsicd"))
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    d=args.run/args.dataset
    data=_read(d/"input.json")
    ids=[]
    seen=Counter()
    for q in sorted((d/"candidates").glob("*.json")):
        shard=_read(q)
        offset=len(ids)
        ids.extend(shard["ids"])
        for r in shard["pairs"]:
            j=r["u"]
            assert offset<=j<len(ids) and ids[j]==r["image_id"]
            assert r["source_span"] in data["l"][r["donor"]]["text"]
            seen[r["donor"],r["source_span"],r["kind"]]+=1
    if ids!=[r["image_id"] for r in data["u"]]:
        raise ValueError("V2 candidate scan is incomplete or does not match the input manifest")
    proof=annotate(data["l"],seen)
    assert len(proof)>0
    results=[dict(donor=j,source_span=span,**v) for (j,span),v in proof.items()]
    summary=Counter()
    for (j,span,k),n in seen.items():
        summary[proof[j,span]["reason"]]+=n
    dest=args.output
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(dict(dataset=args.dataset,source=data["source"],images=len(ids),
                                  candidates=sum(seen.values()),summary=summary,records=results),
                              ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(dest)
    print(args.dataset, len(proof), "unique provenances;", dict(summary),flush=True)


if __name__=="__main__":
    main()

