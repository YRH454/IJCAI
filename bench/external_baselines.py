"""Registry of the compared methods in Table 1 and Table 2.

Every entry is re-trained under the same 10% annotation budget, the same L/U
split and the same SigLIP 2 visual backbone (final visual block + attention
pooling head, 15.4 M trainable of 394 M).  Methods whose official code releases
a different backbone are re-instantiated on SigLIP 2 so that only the
supervision strategy varies; the ``entry`` field records where that adaptation
lives, and ``venue`` matches the manuscript table.

``L_only`` and the caption-target arms (``caption_ot``, ``hard_pl``,
``soft_pl``) are implemented inside this repository.  The remaining rows are
run with the authors' released code and are therefore not duplicated here;
``config`` gives the settings we used for the matched-budget retraining.
"""

REGISTRY = {
    "L_only": dict(
        venue="--", family="supervised", entry="bench/suite/fit_suite.py",
        config=dict(arm="supervised", visible_ratio=0.10),
        note="10% of captions visible, no unlabeled text used",
    ),
    "caption_ot": dict(
        venue="--", family="pseudo-label", entry="bench/baseline_targets.py",
        config=dict(method="caption_ot", iterations=10),
        note="one-way U-image to L-caption optimal transport targets",
    ),
    "hard_pl": dict(
        venue="--", family="pseudo-label", entry="bench/baseline_targets.py",
        config=dict(method="hard_pl"),
        note="argmax pseudo-label over the labeled caption bank",
    ),
    "sclip": dict(
        venue="NeurIPS'23", family="pseudo-label", entry="external",
        config=dict(source="official release", backbone="SigLIP 2", visible_ratio=0.10),
        note="cross-modal pseudo-label refinement, re-run on the shared backbone",
    ),
    "gtr": dict(
        venue="MM'23", family="retrieval", entry="external",
        config=dict(source="official release", backbone="SigLIP 2", visible_ratio=0.10),
        note="global token relation matching",
    ),
    "pc2": dict(
        venue="MM'24", family="caption-generation", entry="external",
        config=dict(source="official release", backbone="SigLIP 2", visible_ratio=0.10,
                    caption_model="BLIP"),
        note="pseudo-caption augmentation; needs a frozen BLIP generator at indexing time",
    ),
    "tbps": dict(
        venue="TIP'25", family="prompt", entry="external",
        config=dict(source="official release", backbone="SigLIP 2", visible_ratio=0.10),
        note="text-side prompt masking with noun-phrase selection",
    ),
    "ptrl": dict(
        venue="TIP'26", family="caption-generation", entry="external",
        config=dict(source="official release", backbone="SigLIP 2", visible_ratio=0.10,
                    generators=("BLIP", "GIT")),
        note="generated captions from two LVLMs; 85 ms per image at indexing",
    ),
    "rcsl": dict(
        venue="AAAI'26", family="semi-supervised", entry="agri_retrieval/rcsl_training.py",
        config=dict(routing="evidence", visible_ratio=0.10),
        note="visible-text-pool adaptation with candidate reranking",
    ),
    "fgclip2_zero": dict(
        venue="--", family="zero-shot", entry="bench/fit_external.py",
        config=dict(arm="zero_shot", trainable=0),
        note="frozen FG-CLIP 2 used directly for retrieval, no adaptation",
    ),
    "ours": dict(
        venue="--", family="proposed", entry="bench/suite/fit_suite.py",
        config=dict(arm="ours_assembled", visible_ratio=0.10,
                    tau=0.70, set_weight=0.15, region_weight=0.10),
        note="reciprocal evidence gating with multi-scale routing",
    ),
}

TABLE_1_ORDER = ("L_only", "caption_ot", "hard_pl", "sclip", "gtr", "pc2",
                 "tbps", "ptrl", "rcsl", "fgclip2_zero", "ours")
TABLE_2_ORDER = ("L_only", "laps", "clip_adapter", "remoteclip", "rcsl", "pc2", "ours")


def describe(name):
    """Human-readable configuration for one row of the comparison tables."""
    entry = REGISTRY[name]
    body = ", ".join(f"{k}={v}" for k, v in entry["config"].items())
    return f"{name} [{entry['venue']}] {entry['note']} ({body})"


if __name__ == "__main__":
    print("Table 1 (RSITMD / RSICD)")
    for key in TABLE_1_ORDER:
        print("  " + describe(key))
    print("Table 2 (AgriRet)")
    for key in TABLE_2_ORDER:
        if key in REGISTRY:
            print("  " + describe(key))
        else:
            print(f"  {key} (retrained on the shared split, official code)")
