"""A two-region, two-sentence assignment test. Inputs are contextualized patches."""
import torch
import torch.nn.functional as F


def last_hidden(model, prefix):
    """Replay the last FFN from its residual input, before layer_norm2."""
    block = model.vision_model.encoder.layers[-1]
    return model.vision_model.post_layernorm(prefix + block.mlp(block.layer_norm2(prefix)))


def region_vectors(model, hidden, masks):
    if masks.shape != hidden.shape[:2] or not masks.bool().any(dim=1).all():
        raise ValueError("Each region must contain at least one valid patch")
    return F.normalize(model.vision_model.head(hidden, masks).float(), dim=-1)


def assignment_margin(region, text):
    """Mean correct cosine minus mean crossed cosine; one observation per image."""
    if region.shape != text.shape or region.ndim != 3 or region.shape[1] != 2:
        raise ValueError("Expected [images, 2, dimension] for both inputs")
    sim = region @ text.transpose(-1, -2)
    return (sim[:, 0, 0] + sim[:, 1, 1] - sim[:, 0, 1] - sim[:, 1, 0]) / 2
