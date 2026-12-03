"""Caption-free region proposals from a locally installed DINOv2-S/14.

A region is the padded extent of a connected component of mutually similar
patches around a seed. Proposals are candidate support, not object annotations.
No image goes to a service. Only the frozen class and patch descriptors run on CPU.
"""
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from PIL import Image


WEIGHTS_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
METHOD = "dinov2-s14-local-connected-affinity-v1"
GRID_LONG = 14
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def model_dir():
    spec = os.environ.get("REGION_DINOV2")
    if not spec:
        raise RuntimeError("Set REGION_DINOV2 to the local facebook/dinov2-small checkpoint directory")
    p = Path(spec).resolve()
    if not all((p / n).is_file() for n in ("config.json", "model.safetensors")):
        raise FileNotFoundError(f"No local DINOv2 config.json/model.safetensors in {p}")
    return p


@lru_cache(maxsize=1)
def _model(p):
    import hashlib
    from transformers import Dinov2Model

    sha = hashlib.sha256()
    with (p / "model.safetensors").open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            sha.update(chunk)
    if sha.hexdigest() != WEIGHTS_SHA256:
        raise ValueError("REGION_DINOV2 checkpoint is not the pinned facebook/dinov2-small file")
    return Dinov2Model.from_pretrained(
        str(p), local_files_only=True, use_safetensors=True, trust_remote_code=False,
    ).to("cpu").eval()


def _grid(image):
    w, h = image.size
    q = max(w, h)
    # Preserve aspect up to patch rounding. Extremely thin images still need
    # enough cells to localize when they are squeezed by the source dataset.
    return max(5, round(h * GRID_LONG / q)), max(5, round(w * GRID_LONG / q))


def _box_metrics(a, b):
    ax, ay, ar, ab = a
    bx, by, br, bb = b
    overlap = max(0, min(ar, br) - max(ax, bx)) * max(0, min(ab, bb) - max(ay, by))
    x, y = (ar - ax) * (ab - ay), (br - bx) * (bb - by)
    return overlap / (x + y - overlap), overlap / min(x, y)


def _candidates(affinity, saliency, gh, gw, limit):
    import cv2

    shape = (gh, gw)
    ys, xs = np.indices(shape, dtype=np.float32).reshape(2, -1)
    n = gh * gw
    # Choose a confident first seed and then spread seeds in both image and
    # appearance space to avoid proposing only the dominant central object.
    first = int(np.argmax(saliency))
    seeds = [first]
    spread = np.full(n, np.inf, dtype=np.float32)
    for i in range(min(13, n - 1)):
        j = seeds[-1]
        pos = np.hypot((ys - ys[j]) / gh, (xs - xs[j]) / gw)
        nov = np.clip((1 - affinity[j]) * 1.25, 0, 1)
        spread = np.minimum(spread, (.5 + .5 * nov) * pos)
        score = spread * (.75 + .25 * saliency)
        score[seeds] = -1
        seeds.append(int(np.argmax(score)))
    cand = {}
    kernel = np.ones((3, 3), np.uint8)
    for j in seeds:
        a = affinity[j].reshape(shape)
        y, x = divmod(j, gw)
        # Every seed supplies multiple plausible levels of extent. We retain
        # only the connected part containing the seed (e.g. one of two trees).
        ts = np.quantile(a, [.47, .61, .74, .84])
        for t in sorted({round(max(float(k), v), 5) for k, v in zip(ts, (.16, .24, .31, .39))}):
            mask = (a >= t).astype(np.uint8)
            # Bridge single-cell holes without growing into outside the image.
            mask |= cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            c = labels[y, x]
            if c == 0:
                continue
            left, top, w, h, area = map(int, stats[c])
            size = w * h / n
            borders = (left == 0) + (top == 0) + (left + w == gw) + (top + h == gh)
            if area < max(3, .028 * n) or min(w, h) < 2 or size > .76 or borders == 4:
                continue
            component = labels == c
            ring = cv2.dilate(component.astype(np.uint8), kernel).astype(bool) & ~component
            inside = float(a[component].mean())
            around = float(a[ring].mean()) if ring.any() else 0.
            mass = area / (w * h)
            # Prefer compact, contrasted support; allow broader look for the
            # full object instead of selecting every small discriminative part.
            scale = min(size / .16, 1.0) - 1.30 * max(0.0, size - .52)
            score = .76 * (inside - around) + .24 * mass + .34 * scale + .10 * saliency[j] - .055 * max(0, borders - 1)
            key = (left, top, left + w, top + h)
            cand[key] = max(score, cand.get(key, -np.inf))

    out = []
    # Preserve a little context at the patch boundary; then suppress repeated
    # components without eliminating all broader candidates.
    for k in sorted(cand, key=lambda b: (-cand[b], b)):
        l, t, r, b = k
        grow_x = max(.42, .06 * (r - l))
        grow_y = max(.42, .06 * (b - t))
        box = tuple(round(z, 6) for z in (max(0., (l - grow_x) / gw), max(0., (t - grow_y) / gh),
                                          min(1., (r + grow_x) / gw), min(1., (b + grow_y) / gh)))
        if (box[2] - box[0]) * (box[3] - box[1]) >= .87:
            continue
        if any(iou > .69 or (iou > .54 and contain > .95)
               for iou, contain in (_box_metrics(box, old) for old in out)):
            continue
        out.append(box)
        if len(out) >= limit:
            break
    return out


def propose_many(images, limit=10, batch_size=12):
    """Return proposal lists in input order; flat/ambiguous images can yield fewer.

    Groups by patch grid to avoid padding tokens from other images. Each returned
    half-open box is normalized xyxy, lies inside the original image, and excludes
    the whole image. The production caller may pass its smaller per-image limit.
    """
    from collections import defaultdict
    import torch
    import torch.nn.functional as F

    images = list(images)
    if not 1 <= limit <= 20 or batch_size < 1:
        raise ValueError("limit must be 1–20 and batch_size must be positive")
    if not images:
        return []
    model = _model(model_dir())
    groups = defaultdict(list)
    for i, image in enumerate(images):
        groups[_grid(image)].append(i)
    out = [None] * len(images)

    with torch.inference_mode():
        for (gh, gw), idx in groups.items():
            for off in range(0, len(idx), batch_size):
                rows = idx[off:off + batch_size]
                px = np.stack([np.asarray(images[i].convert("RGB").resize((14 * gw, 14 * gh), Image.Resampling.BICUBIC), dtype=np.float32)
                               for i in rows])
                px = ((px / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2).copy()
                z = model(pixel_values=torch.from_numpy(px)).last_hidden_state.float()
                p = z[:, 1:]
                assert p.shape[1] == gh * gw
                raw = F.normalize(p, dim=-1)
                sal = (F.normalize(z[:, :1], dim=-1) @ raw.transpose(1, 2)).squeeze(1)
                sal = (sal - sal.amin(1, keepdim=True)) / (sal.amax(1, keepdim=True) - sal.amin(1, keepdim=True)).clamp_min(1e-6)
                p = F.normalize(p - .55 * p.mean(1, keepdim=True), dim=-1)
                affinities = (p @ p.transpose(1, 2)).numpy()
                for i, a, s in zip(rows, affinities, sal.numpy()):
                    out[i] = _candidates(a, s, gh, gw, limit)
    return out


def propose(image, limit=10):
    return propose_many([image], limit=limit)[0]

