"""Local-only SigLIP 2 backbone; checkpoints are supplied by the caller.

Only the final visual block, the attention-pooling head and the temperature are
updated; every other parameter stays frozen. On the SoViT-400m/14 checkpoint this
amounts to 15.4 M of 394 M parameters (3.9%).  The frozen FG-CLIP 2 verifier used
for offline certification lives in the evidence-mining scripts and is never loaded
here, so retrieval cost equals that of a plain dual encoder.
"""
import hashlib
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

TRAINABLE_VISION_BLOCK = -1


def _trainable(name: str, n_blocks: int) -> bool:
    if name == "logit_scale":
        return True
    if name.startswith("vision_model.head."):
        return True
    if name.startswith("vision_model.encoder.layers."):
        try:
            index = int(name.split(".")[3])
        except (IndexError, ValueError):
            return False
        return index == (TRAINABLE_VISION_BLOCK % n_blocks)
    return False


class SigLIP2Student:
    """Thin adapter so downstream call sites keep the old attribute names."""

    def __init__(self, model):
        self._model = model
        self.vision_model = model.vision_model
        self.text_model = model.text_model
        self.logit_scale = model.logit_scale

    def __getattr__(self, item):
        return getattr(self._model, item)

    def parameters(self):
        return self._model.parameters()

    def named_parameters(self):
        return self._model.named_parameters()

    def state_dict(self):
        return self._model.state_dict()

    def to(self, *args, **kwargs):
        self._model.to(*args, **kwargs)
        return self

    def eval(self):
        self._model.eval()
        return self

    def float(self):
        self._model.float()
        return self

    def train(self, mode=True):
        self._model.train(mode)
        self.vision_model.eval()
        self.text_model.eval()
        return self

    @property
    def longtext_head(self):
        """Text-side pooling head, kept under the historical attribute name."""
        return self.text_model.head


def count_trainable(model):
    """Return (trainable, total, percentage) over the wrapped backbone."""
    holder = getattr(model, "_model", model)
    trainable = sum(p.numel() for p in holder.parameters() if p.requires_grad)
    total = sum(p.numel() for p in holder.parameters())
    return trainable, total, 100.0 * trainable / total


def load_model():
    directory = os.environ.get("SIGLIP2_MODEL_DIR") or os.environ.get("FGCLIP2_MODEL_DIR")
    if not directory:
        raise KeyError("set SIGLIP2_MODEL_DIR to a local SigLIP 2 checkpoint")
    MODEL = Path(directory).resolve(strict=True)
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    base = AutoModel.from_pretrained(str(MODEL), local_files_only=True, use_safetensors=True)
    blocks = len(base.vision_model.encoder.layers)
    for name, parameter in base.named_parameters():
        parameter.requires_grad_(_trainable(name, blocks))
    names = [n for n, p in base.named_parameters() if p.requires_grad]
    assert any(n.startswith("vision_model.encoder.layers.") for n in names)
    assert any(n.startswith("vision_model.head.") for n in names)
    assert "logit_scale" in names

    model = SigLIP2Student(base)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return (
        model,
        AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True),
        AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True),
        names,
    )


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def state_digest(value):
    """Canonical digest including tensor contents, safe across torch.save container formats."""
    import torch
    h = hashlib.sha256()

    def visit(obj):
        if isinstance(obj, torch.Tensor):
            tensor = obj.detach().cpu().contiguous()
            h.update(('tensor:' + str(tensor.dtype) + ':' + str(tuple(tensor.shape))).encode())
            h.update(tensor.numpy().tobytes())
        elif isinstance(obj, dict):
            h.update(b'dict:')
            for key in sorted(obj, key=lambda k: (str(type(k)), str(k))):
                visit(key)
                visit(obj[key])
        elif isinstance(obj, (tuple, list)):
            h.update((type(obj).__name__ + ':' + str(len(obj))).encode())
            for item in obj:
                visit(item)
        else:
            h.update((type(obj).__name__ + ':' + repr(obj)).encode())
    visit(value)
    return h.hexdigest()


def protect_raw_annotations():
    import sys
    DATA = Path(os.environ["AGRI_WORKSPACE"]) / "searchagriculture11.16"
    forbidden = os.path.normcase(str((DATA / 'annotations').resolve()))

    def audit(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if path == forbidden or path.startswith(forbidden + os.sep):
                raise PermissionError('Raw annotations are forbidden in cache/training: ' + path)
    sys.addaudithook(audit)
    try:
        with (DATA / 'annotations' / 'train.jsonl').open():
            pass
    except PermissionError:
        return True
    raise AssertionError('Raw annotation audit guard did not block open')
