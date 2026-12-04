"""Pixel-input reference student for a frozen reciprocal evidence plan."""
from dataclasses import dataclass
from typing import Mapping, Optional

from torch import Tensor

from .model import EvidenceRetrievalStudent, ViewTextBatch, alignment_loss
from .reciprocal_evidence import regional_loss


@dataclass
class RegionFactBatch:
    pixels: Tensor
    fact_tokens: Mapping[str, Tensor]
    mass: Tensor


class ReciprocalEvidenceStudent(EvidenceRetrievalStudent):
    """The full last visual block and pooler are trainable; text is fixed."""

    def __init__(self, backbone):
        super().__init__(backbone)
        self.backbone.vision_model.encoder.layers[-1].requires_grad_(True)

    def forward(self, labeled: ViewTextBatch, scenes: Optional[ViewTextBatch] = None,
                regions: Optional[RegionFactBatch] = None):
        scale = self.backbone.logit_scale.detach().exp().clamp(max=100)

        def global_term(batch):
            return alignment_loss(self.encode_views(batch.pixels), self.encode_text(batch.tokens),
                                  scale, batch.keys, batch.concepts)

        labeled_loss = global_term(labeled)
        total = labeled_loss
        out = {"labeled": labeled_loss}
        if scenes is not None:
            out["set"] = global_term(scenes)
            total = total + self.set_weight * out["set"]
        if regions is not None:
            out["region"] = regional_loss(self.encode_views(regions.pixels),
                                          self.encode_text(regions.fact_tokens),
                                          regions.mass, scale)
            total = total + self.region_weight * out["region"]
        return {**out, "total": total}
