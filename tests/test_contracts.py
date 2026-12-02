import sys
from pathlib import Path
import unittest

import torch
from agri_retrieval.regions import assignment_margin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
from fit_external import symmetric_loss
from eval_agriculture import rank_rows


class Contracts(unittest.TestCase):
    def test_one_caption_shared_by_every_image_is_not_a_negative(self):
        x=torch.eye(3)
        loss=symmetric_loss(torch,x,x,torch.tensor(2.),torch.zeros(3,dtype=torch.long),torch.ones(3))
        self.assertAlmostEqual(float(loss),0.)
        self.assertGreater(float(symmetric_loss(torch,x,x,torch.tensor(2.))),0.)

    def test_within_image_swap_cancels_shared_scene(self):
        text=torch.eye(2)[None]
        region=torch.tensor([[[.8,.2],[.1,.9]]])
        d=assignment_margin(region,text)
        self.assertGreater(float(d),0.)
        torch.testing.assert_close(assignment_margin(region.flip(1),text),-d)
        torch.testing.assert_close(assignment_margin(region[:,[0,0]],text),torch.zeros(1))

    def test_original_pair_tie_break(self):
        r=rank_rows([[0.,0.],[0.,0.]],["b","a"])
        self.assertEqual(r["ranks"],[2,1])
