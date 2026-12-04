import unittest

import torch
from torch.nn.functional import normalize

from agri_retrieval.rcsl_candidates import Local, find_literal, tokens, verdict
from agri_retrieval.rcsl_claim_bank import certify
from agri_retrieval.rcsl_routing import Fact, decide, robust_pairs, robust_regions
from agri_retrieval.rcsl_training import (CandidateSelector, EvidenceRouter, VisiblePoolStep,
                                          merge_auxiliary_gradients)


class RCSLEvidence(unittest.TestCase):
    def test_grounded_near_tie_switches_but_unknown_and_large_gap_do_not(self):
        keys = [('road',), ('roof',)]
        atoms = [(i, k, k[0]) for i, k in enumerate(keys)]
        caps = [find_literal(s, atoms) for s in ('A road', 'A roof')]
        evidence = {1: Local((.1, .1, .2, .2), .95)}
        selector = CandidateSelector(caps, [evidence, evidence, {}], keys, [1., 1.])
        i2t, t2i = selector.mine(torch.tensor([[.810, .808], [.810, .782], [.810, .810]]))
        self.assertEqual(i2t.tolist(), [1, 0, 0])
        self.assertEqual(t2i.tolist(), [0, 0])
        i2t, t2i = selector.mine(torch.tensor([[.810, .810], [.810, .782], [.810, .815]]))
        self.assertEqual(t2i.tolist(), [0, 0])

    def test_adjacency_requires_two_confident_distinct_crops(self):
        atoms = [(0, ('road',), 'road'), (1, ('roof',), 'roof')]
        keys = [a[1] for a in atoms]
        left, right = ((.20, .20, .32, .32), (.37, .20, .49, .32))
        evidence = {0: Local(left, .80), 1: Local(right, .62)}
        axis = find_literal('A road left of the roof', atoms)
        self.assertIn(('left', *keys), verdict(axis, evidence, keys, [1., 1.]).claims)
        self.assertNotIn(('left', *keys), verdict(axis, evidence, keys, [1., 1.], adjacency=True).claims)
        self.assertFalse(find_literal('A roof next to a road', atoms).relations)
        near = find_literal('A roof next to a road', atoms, adjacency=True)
        self.assertNotIn(('near', *keys), verdict(near, evidence, keys, [1., 1.], adjacency=True).claims)
        evidence[1] = Local(right, .80)
        self.assertIn(('near', *keys), verdict(near, evidence, keys, [1., 1.], adjacency=True).claims)

    def test_offline_certificate_checks_rivals_and_color(self):
        boxes = [(0., 0., 1., 1.), (.1, .1, .3, .3)]
        scores = [[.05, .05, .05], [.25, .249, .22]]
        args = (boxes, scores, [0, 2], [((1,), ()), ((), ())], {0, 1})
        self.assertEqual(certify(*args, colors={1}, color_fraction=lambda b, i: .01), {})
        result = certify(*args, colors={1}, color_fraction=lambda b, i: .12)
        self.assertEqual(set(result), {1})
        self.assertEqual(result[1].box, boxes[1])

    def test_routing_coverage_and_negation(self):
        crop = Fact(0, 0, ('roof',), 'roof', False)
        anchor = Fact(0, 0, ('roof',), 'roof', True)
        road = Fact(1, 1, ('road',), 'road', False)
        partial = decide(tokens('A red roof'), [crop])
        self.assertEqual((partial.coverage, partial.global_mass, partial.local_mass), (.5, .85, .15))
        self.assertEqual(decide(tokens('no roof'), [crop]).status, 'unknown')
        self.assertEqual(decide(tokens('no roof'), [anchor]).global_mass, .5)
        self.assertEqual(decide(tokens('a roof and a road'), [anchor, road]).global_mass, 1.1)

    def test_unknown_routing_preserves_warmup_and_mining_loss(self):
        t = normalize(torch.tensor([[.6, .8], [.8, -.6]]))
        u = normalize(torch.tensor([[-.1, .7], [.9, .1]]))
        z = normalize(torch.tensor([[.4, .6], [.7, -.8]]))
        plain = VisiblePoolStep(t, 2, 8, 42)
        routed = VisiblePoolStep(t, 2, 8, 42, router=EvidenceRouter(['roof', 'road'], [[], []]))
        for j in (0, 5, 6):
            args = (j, z, [0, 1], [0, 1], lambda i: u[i], lambda: u)
            a, used_a = plain(*args)
            b, used_b = routed(*args)
            self.assertEqual(a.keys(), b.keys())
            self.assertEqual(used_a, used_b)
            torch.testing.assert_close(a['total'], b['total'], rtol=0, atol=0)
        self.assertEqual(plain.matches[0].tolist(), [0, 1])

    def test_robust_terms_keep_competitors_in_denominator(self):
        sim = torch.zeros((2, 2), requires_grad=True)
        torch.testing.assert_close(robust_pairs(sim, torch.tensor([1., 0.])), torch.tensor(.5))
        loss = robust_regions(sim, torch.tensor([[.1, .2], [0., .3]]))
        torch.testing.assert_close(loss, torch.tensor(.1))
        loss.backward()
        self.assertGreater(sim.grad[1, 0], 0.)

    def test_hybrid_caps_gradient_ratio(self):
        a = torch.nn.Parameter(torch.zeros(2))
        a.grad = torch.tensor([0., 4.])
        ratio, scale = merge_auxiliary_gradients([a], [torch.tensor([2., 0.])])
        self.assertEqual((float(ratio), float(scale)), (2., .125))
        torch.testing.assert_close(a.grad, torch.tensor([2., .5]))


if __name__ == '__main__':
    unittest.main()
