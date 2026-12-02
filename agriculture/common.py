"""Access only the local image cache and the legal L/U manifests."""
import os, json, hashlib, sys
from pathlib import Path
WORK=Path(os.environ["AGRI_WORKSPACE"]).resolve(strict=True)
ROOT=WORK/"anchor_design_20261120_01"
DATA=WORK/"searchagriculture11.16"

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def protect_raw_annotations():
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

def read_manifests(folder):
    folder = Path(folder)
    preflight = json.loads((folder / 'preflight.json').read_text(encoding='utf-8'))
    assert preflight.get('status') == 'passed', 'A passed preflight is required'
    def read(name, labeled):
        rows = []
        with (folder / name).open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                assert isinstance(row, dict)
                assert set(row) == ({'image_id', 'image', 'captions'} if labeled else {'image_id', 'image'})
                assert isinstance(row['image_id'], str) and row['image_id']
                assert isinstance(row['image'], str)
                if labeled:
                    assert isinstance(row['captions'], dict) and set(row['captions']) == {'detailed'}
                    assert isinstance(row['captions']['detailed'], dict) and set(row['captions']['detailed']) == {'en'}
                    assert isinstance(row['captions']['detailed']['en'], str) and row['captions']['detailed']['en'].strip()
                image = Path(row['image'])
                assert not image.is_absolute() and '..' not in image.parts
                assert image.parts[:2] == ('images', 'train')
                rows.append(row)
        return rows
    labeled, unlabeled = read('L.jsonl', True), read('U.jsonl', False)
    li, ui = {x['image_id'] for x in labeled}, {x['image_id'] for x in unlabeled}
    assert len(labeled) == len(li) == preflight['l_count'] and len(unlabeled) == len(ui) == preflight['u_count']
    assert len(li) + len(ui) == 7322
    assert not li.intersection(ui)
    return labeled, unlabeled
