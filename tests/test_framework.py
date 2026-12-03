import unittest

import torch
from transformers import SiglipConfig, SiglipModel

from agri_retrieval.evidence import verified_scenes
from agri_retrieval.model import EvidenceRetrievalStudent, ViewTextBatch, alignment_loss, retrieval_scores


class FrameworkTests(unittest.TestCase):
    def test_donor_span_and_crop_may_have_different_donors(self):
        l = [{"image_id":"d1","caption_id":"c1","text":"a red roof"},
             {"image_id":"d2","caption_id":"c2","text":"roof"}]
        u = [{"image_id":"u","image_path":"synthetic.png"}]
        box = [0,.25,.5,1]
        anchor = dict(source_image="d2",source_caption="c2",source_span="roof",phrase="roof",
                      donor=1,box=box,donor_box=box)
        fact = dict(source_image="d1",source_caption="c1",source_span="red roof",phrase="red roof",
                    donor=0,head="roof",start=2,end=10,box=box,anchors=[anchor])
        inputs = dict(source="fixture",l=l,u=u)
        mapping = dict(meta={"source":"fixture","target":{}},rows=[
            dict(image_id="u",u=0,eligible=True,caption="red roof.",facts=[fact])])
        scene, = verified_scenes(inputs,mapping)
        self.assertEqual((scene.facts[0].source_image, scene.facts[0].anchors[0].source_image), ("d1","d2"))
        fact["start"] = 0
        with self.assertRaisesRegex(ValueError, "offsets"):
            list(verified_scenes(inputs,mapping))
        u[0]["text"] = "disallowed"
        with self.assertRaisesRegex(ValueError, "image-only"):
            list(verified_scenes(inputs,mapping))

    def test_partial_overlap_neither_positive_nor_negative(self):
        v = torch.eye(3)
        keys = ["red roof", "red roof", "roof and road"]
        concepts = [frozenset(["roof"]),frozenset(["roof"]),frozenset(["roof","road"])]
        self.assertGreater(float(alignment_loss(v,v,1,keys)), 0)
        self.assertEqual(float(alignment_loss(v,v,1,keys,concepts)), 0)

    def test_global_fallback_and_phrasewise_max(self):
        e=torch.eye(2); empty=e[:0]
        score=retrieval_scores(e,e,[e,empty],[e,empty])
        # Two distinct phrases select different crops; missing either local side falls back.
        torch.testing.assert_close(score,e)
        score=retrieval_scores(e,e,[e,empty],[e[:1],empty])
        torch.testing.assert_close(score,torch.tensor([[.9,0.],[0.,1.]]))

    def test_three_paths_share_one_student_and_freeze_boundary(self):
        torch.manual_seed(1)
        cfg=SiglipConfig(vision_config=dict(hidden_size=16,intermediate_size=24,num_hidden_layers=2,
            num_attention_heads=2,image_size=16,patch_size=8),
            text_config=dict(hidden_size=16,intermediate_size=24,num_hidden_layers=1,num_attention_heads=2,
            vocab_size=64,max_position_embeddings=8))
        student=EvidenceRetrievalStudent(SiglipModel(cfg)).train()
        def pairs(concepts=None):
            return ViewTextBatch(torch.randn(2,3,16,16),{"input_ids":torch.randint(0,64,(2,8))},
                                 ["first","second"],concepts)
        l, s, r = pairs(), pairs([frozenset(["a"]),frozenset(["b"])]), pairs()
        out=student(l,s,r)
        torch.testing.assert_close(student(l)["total"],out["labeled"])
        torch.testing.assert_close(out["total"],out["labeled"]+.15*out["set"]+.10*out["region"])
        p=student.backbone.vision_model.encoder.layers[-1].mlp.fc1.weight
        for name in ("labeled","set","region"):
            grad=torch.autograd.grad(out[name],p,retain_graph=True)[0]
            self.assertGreater(float(grad.norm()),0)
        out["total"].backward()
        for name,p in student.backbone.named_parameters():
            expected=name.startswith(("vision_model.encoder.layers.1.mlp.","vision_model.head."))
            self.assertEqual(p.requires_grad,expected,name)
            self.assertEqual(p.grad is not None,expected,name)
