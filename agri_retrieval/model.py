"""Pixel-input reference model for the public scene-set / literal-span experiments.

Whole images and resized evidence crops use the SAME visual tower. No pseudo-label
teacher is registered as a trainable submodule. See framework_example.py for
batch construction and scene_set_fit.py for the original cached training path.
"""
from dataclasses import dataclass
from typing import FrozenSet, Hashable, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize


@dataclass
class ViewTextBatch:
    pixels: Tensor                         # [B,3,H,W]; either whole images or actual crops
    tokens: Mapping[str, Tensor]           # tokenized text on the same device
    keys: Sequence[Hashable]               # positive group: caption, fact signature, or phrase
    concepts: Optional[Sequence[FrozenSet[str]]] = None  # only for scene sets


def alignment_loss(visual, textual, scale, keys, concepts=None):
    """Symmetric multi-positive InfoNCE. Overlapping unequal fact sets are not negatives."""
    n = len(keys)
    if visual.ndim != 2 or visual.shape != textual.shape or n != len(visual) or n == 0:
        raise ValueError("Expected corresponding [B,D] image/text features and B positive keys")
    logits = (visual.float() @ textual.float().T) * scale
    positive = torch.tensor([[a == b for b in keys] for a in keys], device=logits.device)
    denominator = logits
    if concepts is not None:
        if len(concepts) != n:
            raise ValueError("Expected one concept set per scene")
        disjoint = torch.tensor([[a.isdisjoint(b) for b in concepts] for a in concepts], device=logits.device)
        denominator = logits.masked_fill(~(positive | disjoint), -torch.inf)
    numerator = logits.masked_fill(~positive, -torch.inf)
    return sum((denominator.logsumexp(dim)-numerator.logsumexp(dim)).mean() for dim in (0, 1)) / 2


class EvidenceRetrievalStudent(nn.Module):
    """SigLIP 2 (fixed-resolution): current visual FFN + attention pooling head policy."""
    set_weight, region_weight = 0.15, 0.10

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        vision = self.backbone.vision_model
        vision.encoder.layers[-1].mlp.requires_grad_(True)
        vision.head.requires_grad_(True)
        self.backbone.eval()

    @classmethod
    def from_local(cls, checkpoint):
        from transformers import AutoModel
        return cls(AutoModel.from_pretrained(str(checkpoint), local_files_only=True, use_safetensors=True))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # archive uses eval-mode features; enabled parameters still get gradients
        return self

    def encode_views(self, pixels):
        pooled = self.backbone.vision_model(pixel_values=pixels).pooler_output
        return normalize(pooled.float(), dim=-1)

    @torch.no_grad()
    def encode_text(self, tokens):
        return normalize(self.backbone.get_text_features(**tokens).float(), dim=-1)

    def forward(self, labeled: ViewTextBatch, scenes: Optional[ViewTextBatch] = None,
                regions: Optional[ViewTextBatch] = None):
        """Return component losses and their weighted sum; omission of both U terms is L-only."""
        if (scenes is None) != (regions is None):
            raise ValueError("The paired recipe needs both U batches")
        if labeled.concepts is not None or (scenes is not None and (scenes.concepts is None or regions.concepts is not None)):
            raise ValueError("Concept exclusion applies only to the whole-scene U batch")
        scale = self.backbone.logit_scale.detach().exp().clamp(max=100)

        def term(batch):
            return alignment_loss(self.encode_views(batch.pixels), self.encode_text(batch.tokens),
                                  scale, batch.keys, batch.concepts)
        supervised = term(labeled)
        if scenes is None:
            return {"labeled": supervised, "total": supervised}
        scene, region = term(scenes), term(regions)
        return {"labeled": supervised, "set": scene, "region": region,
                "total": supervised + self.set_weight * scene + self.region_weight * region}


def retrieval_scores(texts: Tensor, images: Tensor, phrases: Sequence[Tensor], crops: Sequence[Tensor]):
    """Score normalized embeddings in [queries, images] order, on small batches.

    phrases[q] and crops[i] are [count,D] tensors (possibly empty). Phrases come
    from the query, not from a training donor. The production scorer works in shards.
    """
    if texts.ndim != 2 or images.ndim != 2 or texts.shape[1] != images.shape[1]:
        raise ValueError("Expected [queries,D] and [images,D]")
    if len(phrases) != len(texts) or len(crops) != len(images):
        raise ValueError("Each query/image must supply its own local feature list")
    score = texts @ images.T
    for j, regions in enumerate(crops):
        if len(regions):
            for i, terms in enumerate(phrases):
                if len(terms):
                    local = (terms @ regions.T).amax(dim=1).mean()
                    score[i, j] = 0.80 * score[i, j] + 0.20 * local
    return score
