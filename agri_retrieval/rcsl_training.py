"""Visible-caption RCSL training core and tested evidence variants."""
from collections import Counter
from functools import lru_cache
import random

import torch

from .rcsl_candidates import K, choose, verdict
from .rcsl_routing import decide, robust_pairs, robust_regions, tokens


class CandidateSelector:
    """Hold detached certification data while cosine shortlists are refreshed."""

    def __init__(self, captions, evidence, keys, weights, *, adjacency=False):
        self.images, self.captions = len(evidence), len(captions)
        self.verify = lru_cache(maxsize=130000)(lambda u, l: verdict(
            captions[l], evidence[u], keys, weights, adjacency=adjacency))

    @torch.no_grad()
    def mine(self, scores):
        if scores.shape != (self.images, self.captions) or not scores.numel():
            raise ValueError("scores must be indexed by unlabeled image and visible caption")
        return self._rank(scores, False), self._rank(scores.T, True)

    def _rank(self, scores, transpose):
        k = min(K, scores.shape[1])
        values, ids = scores.topk(k, dim=1)
        first = scores.argmax(1)
        selected = []
        for q, (values, ids, top) in enumerate(zip(values.tolist(), ids.tolist(), first.tolist())):
            # Preserve the original argmax even when topk omits it on a tie.
            rivals = sorted(((j, v) for j, v in zip(ids, values) if j != top),
                            key=lambda row: (-row[1], row[0]))
            lookup = (lambda j: self.verify(j, q)) if transpose else (lambda j: self.verify(q, j))
            target, _ = choose([(top, values[0]), *rivals[:k - 1]], lookup)
            selected.append(target)
        return torch.tensor(selected, device=scores.device)


class EvidenceRouter:
    """Keep whole-caption matches fixed; allocate local mass from covered spans."""

    def __init__(self, visible_captions, certificates):
        captions = [tokens(text) for text in visible_captions]
        self.lookup = lru_cache(maxsize=65000)(lambda u, l: decide(captions[l], certificates[u]))

    def weights(self, sim, images, captions, labeled_count, edges):
        mass = [1.] * labeled_count
        for u, l in zip(images, captions):
            decision = self.lookup(u, l)
            mass.append(decision.global_mass)
            if decision.local_mass:
                for fact in decision.facts:
                    edges[fact.region, fact.phrase] += decision.local_mass / len(decision.facts)
        return sim.new_tensor(mass)


def configure_last_vision_block(backbone):
    """SigLIP 2: complete final visual block and pooler; freeze the text tower."""
    backbone.requires_grad_(False).eval()
    vision = backbone.vision_model
    block, pooler = vision.encoder.layers[-1], vision.head
    block.float().requires_grad_(True)
    pooler.float().requires_grad_(True)
    vision.post_layernorm.float()
    return block, pooler


def regularized_supervision(z, t, za, ta):
    """Hard bidirectional margin ranking on L, paired alignment, uniformity."""
    s = z @ t.T
    eye = torch.eye(len(z), dtype=torch.bool, device=s.device)
    a = (s - s.diag()[:, None] + .2).clamp_min(0.).masked_fill(eye, 0.)
    b = (s - s.diag()[None, :] + .2).clamp_min(0.).masked_fill(eye, 0.)
    rank = (a.max(1).values + b.max(0).values).sum()

    def uniform(v):
        return torch.log(torch.exp(-2 * torch.pdist(v).square()).mean())

    return rank + (z - t).square().sum(1).mean() + .5 * (uniform(za) + uniform(ta))


class VisiblePoolStep:
    """Train on L images/texts and U images; no hidden U text is read.

    cosines and encoder callbacks use row indexes of fixed training banks.
    Pass either a selector or a router to reproduce the corresponding arm.
    """

    def __init__(self, visible_text_vectors, num_unlabeled, steps, seed, *,
                 selector=None, router=None):
        if steps <= 0 or num_unlabeled <= 0 or not len(visible_text_vectors):
            raise ValueError("positive training banks and step count are required")
        if selector is not None and router is not None:
            raise ValueError("selection and routing were evaluated separately")
        self.lt = visible_text_vectors.detach()
        self.num_unlabeled = num_unlabeled
        rng = random.Random(seed + 132)
        self.random_text_ids = [rng.randrange(len(self.lt)) for _ in range(num_unlabeled)]
        self.warmup = 5 * steps // 8
        self.interval = max(1, steps // 8)
        self.selector, self.router = selector, router
        self.matches = None

    def __call__(self, step, labeled_images, labeled_ids, unlabeled_ids, encode_u, encode_all_u,
                 encode_regions=None, encode_facts=None):
        """Return base/global/local losses and the row indexes of U images used.

        Encoders accept lists of integer row indexes, except encode_all_u
        (no arguments). Image and text callbacks return unit embeddings.
        """
        z = labeled_images
        ui = list(unlabeled_ids)
        if not len(z) or not ui or len(z) != len(labeled_ids):
            raise ValueError("nonempty labeled and unlabeled batches are required")
        t = self.lt[list(labeled_ids)]
        if step >= self.warmup and (self.matches is None or (step - self.warmup) % self.interval == 0):
            with torch.no_grad():
                scores = encode_all_u() @ self.lt.T
                if scores.shape != (self.num_unlabeled, len(self.lt)):
                    raise ValueError("mining scores must cover the entire U and visible text pools")
                self.matches = (self.selector.mine(scores) if self.selector else
                                (scores.argmax(1), scores.argmax(0)))
        ri = [self.random_text_ids[k] for k in ui]
        za = torch.cat([z, encode_u(ui)])
        ta = torch.cat([t, self.lt[ri]])
        base = regularized_supervision(z, t, za, ta)
        terms = {"base": base, "total": base}
        used = set(ui)
        if step < self.warmup:
            return terms, used
        it, ti = self.matches
        mi, mt = ti[ri].tolist(), it[ui].tolist()
        s_ti = torch.cat([z, encode_u(mi)]) @ ta.T
        s_it = torch.cat([t, self.lt[mt]]) @ za.T
        edges = Counter()
        w_ti = w_it = None
        if self.router:
            w_ti = self.router.weights(s_ti, mi, ri, len(z), edges)
            w_it = self.router.weights(s_it, ui, mt, len(z), edges)
        terms["global"] = robust_pairs(s_ti, w_ti) + robust_pairs(s_it, w_it)
        terms["total"] = base + terms["global"]
        if edges:
            if encode_regions is None or encode_facts is None:
                raise ValueError("routed batches require crop and phrase encoders")
            regions = sorted({r for r, _ in edges})
            facts = sorted({f for _, f in edges})
            vr = encode_regions(regions)
            sim = vr @ encode_facts(facts).T
            targets = [[edges[r, f] for f in facts] for r in regions]
            mass = torch.tensor(targets, device=sim.device, dtype=torch.float32)
            terms["local"] = robust_regions(sim, mass)
            terms["total"] = terms["total"] + terms["local"]
        return terms, used | set(mi)


def additive_auxiliary(scene_loss, region_loss, labeled_count):
    """Separate scene and region objective used by the additive hybrid arm."""
    return .15 * labeled_count * scene_loss + .10 * labeled_count * region_loss


@torch.no_grad()
def merge_auxiliary_gradients(parameters, base_gradients, cap=.25):
    """Combine with current auxiliary gradients before unscaling and clipping.

    Save the RCSL gradients, clear .grad, and backpropagate the separate
    auxiliary loss with the same AMP scaling before calling this function.
    """
    parameters, base_gradients = list(parameters), list(base_gradients)
    if not parameters or len(parameters) != len(base_gradients):
        raise ValueError("expected one saved base gradient per parameter")
    aux = [p.grad for p in parameters]
    norm = lambda seq: torch.linalg.vector_norm(torch.stack([g.norm() for g in seq]))
    ratio = norm(aux) / norm(base_gradients).clamp_min(1e-12)
    scale = (cap / ratio.clamp_min(1e-12)).clamp_max(1)
    for p, g in zip(parameters, base_gradients):
        p.grad.mul_(scale).add_(g)
    return ratio, scale
