"""Read the fixed evidence passed from the offline mapper to the retrieval student.

No model, path environment variables, or unseen U captions are needed here.
Both the short fact-set recipe and the literal length-matched recipe are supported.
"""
from dataclasses import dataclass
from math import isfinite
from typing import Iterator, Tuple

from .transfer_v2_evidence import COLORS, _singular

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Anchor:
    source_image: str
    source_caption: str
    span: str
    donor_box: Box
    target_box: Box


@dataclass(frozen=True)
class Fact:
    # The supplier of a longer literal span can differ from the object-anchor donor.
    source_image: str
    source_caption: str
    span: str
    head: str
    target_box: Box
    anchors: Tuple[Anchor, ...]


_ALIASES = {term: root for root, terms in (
    ("child", "child children kid baby toddler boy girl"), ("person", "person people man men woman women adult guy lady ladies"),
    ("bicycle", "bicycle bike"), ("cyclist", "bicycler cyclist bicyclist"), ("car", "car automobile"),
    ("aircraft", "aircraft plane airplane"), ("road", "road street"), ("house", "house home"),
    ("ship", "ship vessel"), ("field", "farmland cropland"), ("tree", "woodland forest"),
    ("grass", "grassland meadow"), ("sea", "sea ocean"), ("hand", "hand finger"),
    ("foot", "foot feet toe")) for term in terms.split()}
_SKIP = COLORS | {"a", "an", "in", "of", "the", "on", "with", "at"}


@dataclass(frozen=True)
class EvidenceScene:
    image_id: str
    caption: str
    facts: Tuple[Fact, ...]

    @property
    def signature(self):
        return frozenset(" ".join(_singular(w) for w in f.span.casefold().split()) for f in self.facts)

    @property
    def concepts(self):
        """Same negative-exclusion vocabulary as the archived set objective."""
        terms = set()
        for f in self.facts:
            terms.update(_singular(w) for w in (f.span.casefold()+" "+f.head).split() if w not in _SKIP)
            head = _singular(f.head.split()[-1])
            terms.add(_ALIASES.get(head, head))
        return frozenset(terms)


def _box(v):
    if len(v) != 4 or not all(isfinite(t) for t in v) or not (0 <= v[0] < v[2] <= 1 and 0 <= v[1] < v[3] <= 1):
        raise ValueError("Expected a nonempty normalized xyxy box")
    return tuple(v)


def verified_scenes(inputs, mapping) -> Iterator[EvidenceScene]:
    """Adapt accepted training records only. The evidence thresholds belong to the mapper."""
    if not inputs.get("source") or inputs["source"] != mapping["meta"]["source"]:
        raise ValueError("Mapping belongs to a different split")
    l, u = inputs["l"], inputs["u"]
    if any(set(row) != {"image_id", "image_path"} for row in u):
        raise ValueError("U must be an image-only manifest")
    if {r["image_id"] for r in l} & {r["image_id"] for r in u}:
        raise ValueError("Visible-caption donors and unpaired targets overlap")

    def source(f):
        i = f["donor"]
        if not 0 <= i < len(l):
            raise ValueError("Unknown donor index")
        donor, span = l[i], f["source_span"]
        if (not span.strip() or f["phrase"] != span.casefold() or donor["image_id"] != f["source_image"]
                or donor["caption_id"] != f["source_caption"] or span not in donor["text"]):
            raise ValueError("Span is not traceable to the named visible caption")
        if "start" in f or "end" in f:
            if not (0 <= f["start"] < f["end"] <= len(donor["text"]) and donor["text"][f["start"]:f["end"]] == span):
                raise ValueError("Literal span offsets do not match")
        return donor["image_id"], donor["caption_id"], span

    seen = set()
    for row in mapping["rows"]:
        if not row["eligible"]:
            continue
        image_id = row["image_id"]
        if not 0 <= row["u"] < len(u) or u[row["u"]]["image_id"] != image_id or image_id in seen:
            raise ValueError("Unknown or duplicate target")
        seen.add(image_id)
        facts = []
        for f in row["facts"]:
            anchors = tuple(Anchor(*source(a), _box(a["donor_box"]), _box(a["box"])) for a in f.get("anchors", [f]))
            if not anchors:
                raise ValueError("Missing source/target grounding")
            facts.append(Fact(*source(f), f["head"], _box(f["box"]), anchors))
        if not facts:
            raise ValueError("An accepted scene cannot be empty")
        if "target" in mapping["meta"]:
            expected = "; ".join(f.span for f in facts) + "."
        else:
            expected = "Visible details: " + "; ".join(sorted(f.span.casefold() for f in facts)) + "."
        if row["caption"] != expected:
            raise ValueError("Assembled caption is inconsistent with its selected facts")
        yield EvidenceScene(image_id, row["caption"], tuple(facts))
