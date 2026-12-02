"""Local-only FG-CLIP 2 backend; weights are supplied by the caller."""
import hashlib, os, random
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

def load_model():
    MODEL = Path(os.environ["FGCLIP2_MODEL_DIR"]).resolve(strict=True)
    import torch
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith('vision_model.head.') or name.startswith('longtext_head.') or name == 'logit_scale')
        if parameter.requires_grad:
            names.append(name)
    assert any(n.startswith('vision_model.head.') for n in names)
    assert any(n.startswith('longtext_head.') for n in names) and 'logit_scale' in names
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    return model, AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True), AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True), names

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
    DATA = Path(os.environ["AGRI_WORKSPACE"])/"searchagriculture11.16"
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
