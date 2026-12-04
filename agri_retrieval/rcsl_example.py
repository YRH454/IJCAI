"""Run one synthetic batch without weights or data: python -m agri_retrieval.rcsl_example."""
import argparse

import torch
from torch.nn.functional import normalize

from .rcsl_candidates import find_literal, tokens
from .rcsl_claim_bank import certify, claim_weights
from .rcsl_routing import Fact
from .rcsl_training import CandidateSelector, EvidenceRouter, VisiblePoolStep


def demo(mode):
    visible = ["A red roof", "A road left of a blue roof"]
    phrases = ["roof", "road", "blue roof"]
    license_rows = [[0], [0, 1, 2]]
    adjacency = mode == "adjacency"
    keys = [tokens(text) for text in phrases]
    spans = [[(i, keys[i], keys[i][-1]) for i in row] for row in license_rows]
    captions = [find_literal(text, row, adjacency=adjacency) for text, row in zip(visible, spans)]
    weights = claim_weights(captions, len(phrases))
    boxes = [(0., 0., 1., 1.), (.2, .2, .32, .32), (.4, .2, .5, .32)]
    certificates = certify(boxes, [[.05, .05, .05], [.03, .30, .05], [.04, .04, .31]],
                           [0, 1, 2], [((), ())] * 3, {0, 1, 2})
    selector = (CandidateSelector(captions, [certificates, {}], keys, weights, adjacency=adjacency)
                if mode in {"guided", "adjacency"} else None)
    router = (EvidenceRouter(visible, [[Fact(0, 0, keys[0], "roof", False)],
                                       [Fact(1, 1, keys[1], "road", False)]])
              if mode == "routed" else None)
    text = normalize(torch.tensor([[1., 0.], [1., .2]]))
    images = torch.nn.Parameter(torch.tensor([[1., .08], [1., .17]]))
    crops = torch.nn.Parameter(torch.tensor([[0.9, 0.1], [0.7, 0.3]]))
    facts = normalize(torch.tensor([[1., 0.], [.5, .5], [0., 1.]]))
    step = VisiblePoolStep(text, len(images), steps=8, seed=42, selector=selector, router=router)
    losses, used = step(5, normalize(images), [0, 1], [0, 1], lambda ids: normalize(images[ids]),
                        lambda: normalize(images), lambda ids: normalize(crops[ids]),
                        lambda ids: facts[ids])
    losses["total"].backward()
    print(mode, {k: round(float(v.detach()), 5) for k, v in losses.items()}, "U rows", sorted(used))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("visible", "guided", "adjacency", "routed"))
    demo(parser.parse_args().mode)
