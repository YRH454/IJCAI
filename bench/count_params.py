"""Report trainable and total parameters of the retrieval student.

Usage:
    python -m bench.count_params --checkpoint /path/to/siglip2
    python -m bench.count_params --expected

Without a checkpoint the script prints the numbers reported in the manuscript so
that they can be checked against Table 1 of the paper.
"""

import argparse
import os
import sys

REPORTED = dict(trainable=15_400_000, total=394_000_000, ratio_pct=3.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="local SigLIP 2 directory")
    ap.add_argument("--expected", action="store_true", help="print reported values only")
    args = ap.parse_args()

    if args.expected or not args.checkpoint:
        print("SigLIP 2 SoViT-400m/14, final visual block + attention head + temperature")
        print(f"  trainable : {REPORTED['trainable']:,} ({REPORTED['ratio_pct']}%)")
        print(f"  total     : {REPORTED['total']:,}")
        return 0

    os.environ["SIGLIP2_MODEL_DIR"] = args.checkpoint
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
    from runtime import count_trainable, load_model

    model, _, _, names = load_model()
    trainable, total, ratio = count_trainable(model)
    print(f"trainable groups : {len(names)} tensors")
    print(f"  trainable : {trainable:,} ({ratio:.1f}%)")
    print(f"  total     : {total:,}")
    hi = REPORTED["trainable"] * 1.05
    lo = REPORTED["trainable"] * 0.95
    ok = lo <= trainable <= hi
    print(f"  within +-5% of the reported 15.4 M: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
