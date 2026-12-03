"""Visual evidence checks for literal donor phrases.

A shorter positive must be a real source substring. Alternative text prompts
judge whether a crop distinguishes a refinement from its ancestor or a visual
confuser; those prompts are not new pseudo labels.
"""
import re
from collections import defaultdict
import numpy as np


COLORS = frozenset("red green yellow blue black white orange pink purple brown grey gray".split())
SPORTS = {
    "basketball": "basketball", "tennis": "tennis", "volleyball": "volleyball",
    "badminton": "badminton", "baseball": "baseball", "softball": "baseball",
    "football": "football", "soccer": "football", "rugby": "rugby", "hockey": "hockey",
}
SPORT_TERMS = {
    "court": ("basketball", "tennis", "volleyball", "badminton"),
    "field": ("football", "baseball", "rugby", "basketball"),
    "stadium": ("football", "baseball", "rugby"), "ground": ("football", "baseball", "rugby"),
    "player": ("football", "baseball", "tennis", "basketball", "hockey"),
    "playground": ("basketball", "tennis", "volleyball"),
}
SHAPES = {
    "oval": "oval", "elliptical": "oval",
    "round": "circular", "circle": "circular", "circular": "circular",
    "rectangle": "rectangular", "rectangular": "rectangular",
    "square": "square", "triangle": "triangular", "triangular": "triangular",
}
MATERIALS = {"stone", "brick", "wood", "wooden", "concrete", "steel", "metal"}
MATERIAL_HEAD = {"wall", "floor", "fence", "bridge", "bench", "roof", "table"}
CONTENTS = {"oil", "water", "fuel", "gas", "petroleum", "chemical", "food", "diesel", "waste"}
CONTAINERS = {"tank", "container", "barrel", "drum", "pipeline", "pipe", "reservoir"}
PURPOSE = {"teaching", "school", "hospital", "office", "workshop", "factory",
           "government", "terminal", "university", "business", "military"}
PURPOSE_HEAD = {"building", "complex", "district", "facility", "area", "room"}
INVISIBLE_ACTION = {"advertising", "guarding", "awaiting", "imagining", "planning",
                    "wanting", "intending", "enjoying", "remembering"}
ACTION_RIVALS = {
    "eating": ("holding {}", "{} near a face"),
    "drinking": ("holding {}", "carrying {}"),
    "playing": ("holding {}", "standing near {}"),
    "wearing": ("holding {}", "{} lying nearby"),
    "riding": ("standing near {}", "holding {}"),
    "painting": ("standing near {}", "holding {}"),
    "cutting": ("holding {}", "standing near {}"),
}
# Parser false positives tend to be verbs, image metadata, or abstract nouns.
NONGROUNDED = frozenset(
    "anything anywhere type types kind kinds variety varieties quantity quantities number numbers "
    "object objects thing things photo photos image images view views imagery satellite "
    "elevation age century years era temperature smell location situation place "
    "playing singing running walking sitting standing leaning wearing parking "
    "leaps sits lies looks smiles sleeps appears traverses locate".split()
)
# Some category names are lexical units. Their last word alone can mean an
# unrelated object (e.g. a tank vehicle), so keep the recognizable category
# intact while still requiring absolute crop evidence and rival checks.
LEXICAL_UNITS = frozenset(
    ("traffic light", "storage tank", "swimming pool", "lawn mower",
     "shopping cart", "mountain bike", "railway station", "train station",
     "highway flyover", "fire truck", "baseball bat", "tennis racket",
     "traffic cone", "power line", "railway bridge", "electrical tower")
)
CONFUSERS = {
    "crack": ("surface seam", "field boundary", "straight surface line"),
    "farmland": ("bare ground", "grassland", "empty fields"),
    "storage tank": ("circular building", "circular swimming pool"),
    "runway": ("wide road", "parking area", "aircraft taxiway"),
    "forest": ("grassland", "scattered trees"),
}
THRESHOLDS = {
    "parent": {"compound": (0.001, 0.005), "color": (0.003, 0.008),
               "activity": (0.004, 0.010)},
    "rival": {"object": (0.001, 0.005), "compound": (0.001, 0.006),
              "color": (0.002, 0.006), "activity": (0.002, 0.007)},
    "object_rival": (0.001, 0.005),
}
GRAY = {"grey": "gray", "gray": "gray"}


def _singular(word):
    """A light nominal inflection normalizer for rule lookup only."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def _normalized_object(form):
    v = form.split()
    return " ".join(v[:-1] + [_singular(v[-1])])


def _base_head(row):
    """Rescue colors mis-tagged by the parser as noun compounds."""
    text, head, kind = row["text"].casefold(), row["head"].casefold(), row["kind"]
    if kind == "object" and len(text.split()) > 1:
        prefix, suffix = text.split(" ", 1)
        # Lexical homonyms are not literal pixel claims.
        if prefix in COLORS and suffix not in {"peel", "juice", "tree", "trees", "bear", "bears",
                                                 "sea", "tea", "wine", "board"}:
            head, kind = suffix, "color"
    return text, head, kind


def _signal_allowed(text, head, kind="object"):
    """Block claims a crop cannot establish, irrespective of CLIP margin."""
    hw = head.split()
    if not hw or hw[-1] in NONGROUNDED or _singular(hw[-1]) in NONGROUNDED:
        return "not_a_visible_object"
    h = _singular(hw[-1])
    if h in CONTAINERS and set(hw[:-1]) & CONTENTS:
        return "contents_not_visible"
    if h in PURPOSE_HEAD and set(hw[:-1]) & PURPOSE:
        return "purpose_not_visible"
    if kind == "activity":
        if text.split()[0] in INVISIBLE_ACTION:
            return "intent_not_visible"
        if len(hw) > 1 and hw[0] in COLORS:
            # Keep the literal colored object as a color candidate instead of
            # letting the action score smuggle a color past the pixel gate.
            return "requires_separate_color_evidence"
    return None


def _suffix(form, candidate):
    """Find a token-aligned literal suffix without changing case or wording."""
    m = re.search(r"(?:^| )(" + re.escape(candidate) + r")$", form, flags=re.IGNORECASE)
    return m.group(1) if m else None


def _parent_texts(text, head, kind):
    # Keep a lexical unit as the nearest meaningful comparison; don't fall
    # through e.g. from 'oil storage tanks' to the ambiguous 'tanks'.
    cand = []
    if text != head:
        cand.append(head)
    tokens = head.split()
    if _normalized_object(head) not in LEXICAL_UNITS:
        for k in range(1, len(tokens)):
            shortened = " ".join(tokens[k:])
            cand.append(shortened)
            if _normalized_object(shortened) in LEXICAL_UNITS:
                break
    return [t for t in dict.fromkeys(cand) if len(t) >= 3 and not _signal_allowed(t, t)]


def _rivals_for(text, head, kind, activities):
    hs = head.split()
    noun = hs[-1]
    one = _singular(noun)
    others = []
    if kind == "color":
        color = text.split()[0]
        others.extend(c + " " + head for c in sorted(COLORS - {"grey"})
                      if GRAY.get(c, c) != GRAY.get(color, color))
    elif kind == "activity":
        verb = text.split()[0]
        # If the training bank has other actions for the same object, they
        # provide competition without becoming new labels.
        others.extend(v for v in activities.get(head, ()) if v.split()[0] != verb)
        others.extend(t.format(head) for t in ACTION_RIVALS.get(verb, ()))
    else:
        mods = hs[:-1]
        tags = {SPORTS[w] for w in mods if w in SPORTS}
        if tags and one in SPORT_TERMS:
            others.extend(x + " " + noun for x in SPORT_TERMS[one] if SPORTS[x] not in tags)
        shape = {SHAPES[w] for w in mods if w in SHAPES}
        if shape:
            tail = " ".join(w for w in hs if w not in SHAPES)
            others.extend(sh + " " + tail for sh in sorted(set(SHAPES.values()) - shape))
        if one in MATERIAL_HEAD and set(mods) & MATERIALS:
            cur = set(mods)
            if cur & {"wood", "wooden"}: cur |= {"wood", "wooden"}
            if cur & {"metal", "steel"}: cur |= {"metal", "steel"}
            others.extend(x + " " + noun for x in sorted({"stone","brick","wooden","concrete","metal"} - cur))
        for key in dict.fromkeys((_normalized_object(head), one)):
            others.extend(CONFUSERS.get(key, ()))
    return tuple(x for x in dict.fromkeys(others) if x != text)


def prepare_bank(bank):
    """Return (literal phrases, scoring prompts, aligned acceptance specs).

    Filter the specs with eligible == False before per-model top-k. They can be
    kept as rows for rejection accounting. Each spec's prompt index addresses
    the corresponding phrase text in the ordered scoring prompts.
    """
    rows = {}
    def add(text, head, kind, donors):
        if not donors or not text:
            return
        slot = rows.setdefault((text, head, kind), {})
        for key, span in donors.items():
            if span.casefold() != text:
                raise ValueError(f"nonliteral donor substring for {text!r}")
            slot.setdefault(str(key), span)
    for row in bank:
        text, head, kind = _base_head(row)
        add(text, head, kind, row["donors"])
        for parent in _parent_texts(text, head, kind):
            a, h, k = _base_head(dict(text=parent, head=parent, kind="object"))
            add(a, h, k,
                {str(k): suffix for k, span in row["donors"].items() if (suffix := _suffix(span, parent))})
    phrases = [dict(text=t,head=h,kind=k,donors=d) for (t,h,k),d in sorted(rows.items())]
    activities = defaultdict(list)
    for p in phrases:
        if p["kind"] == "activity":
            activities[p["head"]].append(p["text"])
    prompts = dict.fromkeys(p["text"] for p in phrases)
    pending = []
    for p in phrases:
        text, head, kind = p["text"],p["head"],p["kind"]
        blocked = _signal_allowed(text, head, kind)
        parents = _parent_texts(text, head, kind) if not blocked else ()
        rivals = _rivals_for(text, head, kind, activities) if not blocked else ()
        # A color or action cannot compensate for confusion about the object.
        stem_rivals = (_rivals_for(head, head, "object", activities)
                       if kind != "object" and not blocked else ())
        for x in (head, *parents, *rivals, *stem_rivals):
            prompts.setdefault(x, None)
        e_kind = "compound" if kind == "object" and parents else kind
        pending.append((text, head, e_kind, blocked, parents, rivals, stem_rivals))
    prompt_texts = list(prompts)
    idx = {t: j for j, t in enumerate(prompt_texts)}
    specs = []
    for text, head, kind, blocked, parents, rivals, stem_rivals in pending:
        specs.append(dict(prompt=idx[text], kind=kind, eligible=blocked is None, block_reason=blocked,
                          parents=tuple(idx[x] for x in parents), rivals=tuple(idx[x] for x in rivals),
                          stem=idx[head], stem_rivals=tuple(idx[x] for x in stem_rivals)))
    return phrases, prompt_texts, specs


def accept(spec, scores_by_model_for_crop):
    """Check cross-model margins after base rank and localization evidence.

    The score array has shape [2, n_prompts] in prepare_bank prompt order. Color
    also needs local pixel support in the calling code. A pixel fraction alone
    does not prove that the named object has that color.
    """
    kind = spec["kind"]
    audit = dict(kind=kind, reason=spec["block_reason"])
    if not spec["eligible"]:
        return False, audit
    z = np.asarray(scores_by_model_for_crop)
    if z.ndim != 2 or z.shape[0] != 2:
        raise ValueError("expected 2 image/text models by n_prompts")
    def compare(prefix, tgt, candidates, limits):
        if not candidates:
            return True
        other = z[:, candidates]
        best = np.argmax(other, axis=1)
        margins = z[:, tgt] - other[np.arange(2),best]
        audit[prefix + "_margin"] = [float(m) for m in margins]
        audit["hardest_" + prefix] = [candidates[int(k)] for k in best]
        return bool(np.isfinite(margins).all() and min(margins) >= limits[0] and margins.mean() >= limits[1])
    if spec["parents"] and not compare("parent", spec["prompt"], spec["parents"], THRESHOLDS["parent"][kind]):
        audit["reason"] = "no_refinement_gain"
        return False, audit
    if not compare("stem_rival", spec["stem"], spec["stem_rivals"], THRESHOLDS["object_rival"]):
        audit["reason"] = "bare_object_confused"
        return False, audit
    if not compare("rival", spec["prompt"], spec["rivals"], THRESHOLDS["rival"][kind]):
        audit["reason"] = "ambiguous_alternative"
        return False, audit
    audit["reason"] = "supported"
    return True, audit


def query_local_bank(bank):
    """Choose one useful literal query term per nested group of spans.

    Only the localized score needs these terms. The global score still sees
    the unmodified full query. Don't double-count a noun and its refinement.
    """
    by_query = defaultdict(dict)
    for p in bank:
        text, head, kind = _base_head(p)
        for i, span in p["donors"].items():
            options = [(text, head, kind), *(_base_head(dict(text=x, head=x, kind="object"))
                                              for x in _parent_texts(text, head, kind))]
            for t, h, k in options:
                if not _signal_allowed(t, h, k) and (sub := _suffix(span, t)):
                    by_query[str(i)].setdefault(t, (sub, h, k))
                    break
    out = defaultdict(dict)
    for i, candidates in by_query.items():
        shorter = set()
        for t, (_, h, k) in candidates.items():
            shorter.update(x for x in _parent_texts(t, h, k) if x in candidates)
        for t, (sub, _, _) in candidates.items():
            if t not in shorter:
                out[t][i] = sub
    return [dict(text=t, donors=out[t]) for t in sorted(out)]

