"""Index literal source spans from the visible L captions only."""
import argparse
import json
from pathlib import Path
from common import WORK, protect_raw_annotations, read_manifests
from surface_facts import extract_surface_facts

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();protect_raw_annotations()
    labeled,_=read_manifests(WORK/"anchor_contrast_20261121_01/subset")
    split=json.loads((WORK/"anchor_contrast_20261121_01/selection/splits_frozen.json").read_text(encoding="utf-8"))
    assert {r["image_id"] for r in labeled}==set(split["labels"]["C42"])
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open("x",encoding="utf-8") as out:
        for row in labeled:
            facts=extract_surface_facts(row["captions"]["detailed"]["en"])
            out.write(json.dumps(dict(image_id=row["image_id"],facts=facts),ensure_ascii=False)+"\n")
