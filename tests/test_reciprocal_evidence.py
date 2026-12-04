import unittest

import torch

from agri_retrieval.reciprocal_evidence import Edge, covered_scenes, reciprocal_matches, regional_loss
from agri_retrieval.reciprocal_plan import match_plan


class ReciprocalTests(unittest.TestCase):
    def test_conflicts_and_unknown_edges_do_not_become_positives(self):
        v = torch.eye(3)
        certified = [Edge(0,0,"roof",True), Edge(1,1,"road"),
                     Edge(0,2,"tree"), Edge(2,0,"roof")]
        found = reciprocal_matches(v,v,certified,chunk=1)
        self.assertEqual([m.edge for m in found], certified[:2])
        self.assertFalse(covered_scenes(["X","X","Y"], certified, found, ["X","Y"]))
        self.assertEqual(covered_scenes(["X","X","Y"], certified[:2], found, ["X","Y"]), {"X"})

    def test_multiple_regions_can_retrieve_same_fact_and_ties_do_not_pick_one(self):
        v = torch.tensor([[1.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        es = [Edge(0,0,"roof"), Edge(1,0,"roof"), Edge(2,1,"road"), Edge(3,2,"tree")]
        matches = reciprocal_matches(v,torch.eye(3),es)
        self.assertEqual([m.edge for m in matches], es)
        self.assertAlmostEqual(matches[0].fact_to_region,.75)
        self.assertEqual(matches[0].fact_to_region,matches[1].fact_to_region)
        self.assertEqual(reciprocal_matches(v,torch.eye(3),es,min_percentile=.80)[0].edge,es[2])
        self.assertEqual(reciprocal_matches(torch.ones(4,3),torch.ones(3,3),es), [])

    def test_soft_targets_are_normalized_independently_in_each_direction(self):
        u = torch.eye(3,requires_grad=True)
        t = torch.eye(3)[:2]
        mass = torch.tensor([[.8,0.],[.6,.9],[0.,.7]])
        z = u @ t.T
        a = -sum((mass[k] / mass[k].sum() * z[k].log_softmax(0)).sum()
                 for k in range(len(u))) / len(u)
        b = -sum((mass[:,k] / mass[:,k].sum() * z[:,k].log_softmax(0)).sum()
                 for k in range(len(t))) / len(t)
        loss = regional_loss(u,t,mass,torch.tensor(1.))
        torch.testing.assert_close(loss,(a+b)/2)
        loss.backward()
        self.assertTrue(torch.isfinite(u.grad).all() and u.grad.norm() > 0)
        mass[2] = 0.
        with self.assertRaisesRegex(ValueError, "positive"):
            regional_loss(u,t,mass,torch.tensor(1.))

    def test_plan_keeps_region_only_rows_and_rejects_eval(self):
        cs = {"split":"train", "region_owners":["A","A","B"],"scene_candidates":["A"],
              "edges":[dict(region=0,fact=0,head="roof",whole_anchor=True),
                       dict(region=1,fact=1,head="road"),dict(region=2,fact=2,head="tree")]}
        e = dict(regions=torch.eye(3),facts=torch.eye(3))
        p = match_plan(cs,e)
        self.assertEqual(p["scene_owners"],["A"])
        self.assertEqual(len(p["matches"]),3)
        self.assertEqual(p["matches"][2]["region"],2)
        with self.assertRaisesRegex(ValueError, "training"):
            match_plan({**cs,"split":"validation"},e)



class ReciprocalStudentTests(unittest.TestCase):
    def test_partial_evidence_reaches_full_last_attention_block_without_scene(self):
        from transformers import SiglipConfig, SiglipModel
        from agri_retrieval.model import ViewTextBatch
        from agri_retrieval.reciprocal_student import RegionFactBatch, ReciprocalEvidenceStudent

        torch.manual_seed(4)
        cfg = SiglipConfig(
            vision_config=dict(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                               num_attention_heads=2, image_size=16, patch_size=8),
            text_config=dict(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                             num_attention_heads=2, vocab_size=64, max_position_embeddings=8),
        )
        m = ReciprocalEvidenceStudent(SiglipModel(cfg))
        def tokens():
            return {"input_ids": torch.randint(0,64,(2,8))}
        l = ViewTextBatch(torch.randn(2,3,16,16),tokens(),["first","second"])
        u = RegionFactBatch(torch.randn(3,3,16,16),tokens(),
                            torch.tensor([[1.,0.],[.8,0.],[0.,1.]]))
        out = m(l,regions=u)
        self.assertNotIn("set",out)
        torch.testing.assert_close(out["total"],out["labeled"] + .10 * out["region"])
        param = m.backbone.vision_model.encoder.layers[-1].self_attn.q_proj.weight
        self.assertGreater(float(torch.autograd.grad(out["region"],param)[0].norm()),0)
        self.assertFalse(any(p.requires_grad for p in m.backbone.vision_model.encoder.layers[0].parameters()))
        self.assertFalse(any(p.requires_grad for p in m.backbone.text_model.parameters()))
