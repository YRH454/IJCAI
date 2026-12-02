"""Caption-target baselines for a fixed labeled/unlabeled training split.

All three use the same one-way U-image to L-caption cross entropy. They do
not read unlabeled captions, add negatives to the supervised loss, or change
the caller's gradient budget. This is not the full S-CLIP objective.
"""

import math

import torch
import torch.nn.functional as F


METHODS = ("hard_pl", "soft_pl", "caption_ot")


def _check_features(left, right):
    if (
        left.ndim != 2
        or right.ndim != 2
        or min(left.shape) == 0
        or min(right.shape) == 0
        or left.shape[1] != right.shape[1]
    ):
        raise ValueError("expected nonempty [rows, dim] feature matrices with the same dim")
    if left.device != right.device or not (left.is_floating_point() and right.is_floating_point()):
        raise ValueError("feature matrices must be floating point and on the same device")


def _check_scale(scale, device):
    if not isinstance(scale, torch.Tensor) or scale.numel() != 1:
        raise ValueError("scale must be a one-element tensor: exp(logit_scale)")
    if not scale.is_floating_point() or scale.device != device:
        raise ValueError("scale must be floating point and on the feature device")
    # Avoid a device synchronization on every GPU training step. Diagnostics
    # below validate the numeric scale when explicitly requested on GPU.
    if device.type == "cpu":
        value = float(scale.detach())
        if not math.isfinite(value) or value <= 0:
            raise ValueError("scale must be finite and positive")


@torch.no_grad()
def caption_targets(
    unlabeled_image,
    labeled_image,
    scale,
    *,
    method,
    iterations=10,
    target_temperature=None,
    diagnostics=False,
):
    """Return detached (U rows x L rows) target distributions and audit stats.

    Caller supplies L2-normalized embeddings; the L rows are the current
    labeled batch in the main run. Their order is also the caption order.
    Default target temperature is 1/scale, with scale = exp(logit_scale).
    A fixed positive target_temperature affects Soft-PL and OT only; the
    student caption logits continue to use their own scale.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    if method == "caption_ot" and (
        type(iterations) is not int or iterations <= 0
    ):
        raise ValueError("OT iterations must be a positive integer")
    if target_temperature is not None:
        target_temperature = float(target_temperature)
        if not math.isfinite(target_temperature) or target_temperature <= 0:
            raise ValueError("target_temperature must be finite and positive")
    _check_features(unlabeled_image, labeled_image)
    device = unlabeled_image.device
    _check_scale(scale, device)
    n_u, n_l = len(unlabeled_image), len(labeled_image)
    stats = {}

    with torch.autocast(device_type=device.type, enabled=False):
        if method == "caption_ot":
            cost = 1 - unlabeled_image.double() @ labeled_image.double().T
            tau = (1 / scale.detach().double().reshape(())
                   if target_temperature is None else target_temperature)
            kernel = -cost / tau
            log_a = kernel.new_full((n_u,), -math.log(n_u))
            log_b = kernel.new_full((n_l,), -math.log(n_l))
            log_v = torch.zeros_like(log_b)
            for _ in range(iterations):
                log_u = log_a - torch.logsumexp(kernel + log_v[None, :], dim=1)
                log_v = log_b - torch.logsumexp(kernel + log_u[:, None], dim=0)
            log_plan = kernel + log_u[:, None] + log_v[None, :]
            q = torch.softmax(log_plan, dim=1).float()
            if diagnostics:
                row = torch.exp(torch.logsumexp(log_plan, dim=1))
                col = torch.exp(torch.logsumexp(log_plan, dim=0))
                stats.update(
                    iterations=iterations,
                    row_marginal_residual_l1=float((row - 1 / n_u).abs().sum()),
                    column_marginal_residual_l1=float((col - 1 / n_l).abs().sum()),
                )
        else:
            similarities = unlabeled_image.float() @ labeled_image.float().T
            if method == "hard_pl":
                tau = None
                q = F.one_hot(similarities.argmax(dim=1), num_classes=n_l).float()
            else:
                if target_temperature is None:
                    detached_scale = scale.detach().float().reshape(())
                    tau = 1 / detached_scale
                    logits = similarities * detached_scale
                else:
                    tau = target_temperature
                    logits = similarities / tau
                q = torch.softmax(logits, dim=1)

        if diagnostics:
            scale_value = float(scale.detach())
            if not math.isfinite(scale_value) or scale_value <= 0 or not bool(torch.isfinite(q).all()):
                raise ValueError("nonfinite caption targets or invalid scale")
            counts = torch.bincount(q.argmax(dim=1), minlength=n_l)
            stats.update(
                method=method,
                scale=scale_value,
                target_temperature=None if tau is None else float(tau),
                num_unlabeled=n_u,
                num_labeled=n_l,
                q_row_max_error=float((q.sum(dim=1) - 1).abs().max()),
                entropy_mean=float(-(q * q.clamp_min(1e-30).log()).sum(dim=1).mean()),
                anchor_argmax_coverage=float((counts > 0).float().mean()),
                anchor_argmax_counts=counts.cpu().tolist(),
            )
    return q, stats


def caption_target_loss(
    unlabeled_image,
    labeled_image,
    labeled_text,
    scale,
    *,
    method,
    iterations=10,
    target_temperature=None,
    target_features=None,
    diagnostics=False,
):
    """Return (loss, stats) without applying the caller's auxiliary weight.

    By default targets are recomputed from the current visual features and
    detached. To use a frozen teacher instead, supply its normalized image
    features as target_features=(U_image, L_image) with the same row orders.
    Set target_temperature explicitly if teacher assignments must also be
    independent of changes to the student's training scale.
    """
    _check_features(unlabeled_image, labeled_text)
    if len(labeled_image) != len(labeled_text):
        raise ValueError("each labeled image must have one same-row caption")
    target_u, target_l = (unlabeled_image, labeled_image) if target_features is None else target_features
    if len(target_u) != len(unlabeled_image) or len(target_l) != len(labeled_text):
        raise ValueError("target features must have the same U and L row counts")
    if target_u.device != unlabeled_image.device:
        raise ValueError("target and student features must be on the same device")
    q, stats = caption_targets(
        target_u, target_l, scale, method=method, iterations=iterations,
        target_temperature=target_temperature, diagnostics=diagnostics,
    )
    with torch.autocast(device_type=unlabeled_image.device.type, enabled=False):
        logits = scale.float().reshape(()) * (unlabeled_image.float() @ labeled_text.float().T)
        loss = -(q * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    return loss, stats
