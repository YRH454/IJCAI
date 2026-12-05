# Running the code without publishing private artifacts

Use Python 3.9+ and install the appropriate CUDA build of PyTorch plus the dependencies in [requirements.txt](../requirements.txt). The original runs used PyTorch 2.5.1, Transformers 4.57.6 and the local FG-CLIP 2 checkpoint, revision `430fbc8a912c86fd4de601381b6245a0edab22f0`. Set `FGCLIP2_MODEL_DIR` to your local checkpoint directory. Model loading is local-only; no script uploads anything. Run commands from the repository root.

### Agricultural experiment

Set `AGRI_WORKSPACE` to a **private** experiment root, separate from this checkout. The historical protocol uses these local inputs:

| Relative to the private root | Contents / reader |
|---|---|
| `anchor_design_20261120_01/` | Training image features, duplicate proxy groups, frozen coverage design and its receipts |
| `anchor_contrast_20261121_01/subset/` | Legal L manifest (ID, image, detailed English), U manifest (ID, image only), split checks, supervised prefix shards |
| `anchor_contrast_20261121_01/selection/` | Locked C42 split and audit exclusions |
| `anchor_contrast_20261121_01/{surface_probe,compositional_map}/` | Train-only donor spans, detector/window caches and review inputs |
| `sclip_20261118_01/cache/` | Image-only patch shards, attention masks and index checksums |
| `searchagriculture11.16/` | Local pixels; raw annotations are blocked during matching and training |
| `IJCAI/main_run_20261201/agriculture_merge_20261202/` | Frozen schedule and pseudo-pair rows with provenance and weights |
| `supervised_fraction_20261118_01/validation_frozen_cache/` | FP32 development prefixes and receipt; evaluation only |

1. [Coverage](../agriculture/select_anchors.py) first chooses anchors from image-only features. [Contrast selection](../agriculture/select_contrast.py) consumes the frozen preliminary design, independent reserved IDs and cached patches. On an existing workspace, use the frozen split; these scripts intentionally refuse to overwrite it. To regenerate the contrast tail, use a fresh `AGRI_SELECTION_DIR` **inside** the private root, with the supplied [policy](../agriculture/policy.json) as `policy.json`. The historical selector also expects the original model files and preliminary design script at their archived relative paths for hash verification.
2. [Fact extraction](../agriculture/extract.py) reads the visible English captions and writes source facts. [Mining](../agriculture/mine_candidates.py) combines frozen donor and target-window evidence. It requires the private `selection/prior_visual_exclusions.json` (three prior audit image IDs, extracted from the original run; do not replace with an empty list), in addition to the other archived exclusions. Use `--rank-length` for the formal first batch. [Assembly](../agriculture/assemble.py) checks each source span against L and combines compatible properties. [Quality selection](../agriculture/select_quality.py) takes an existing full nomination pool for the second batch. Later reviewed/supplemented cohorts are **input manifests**, not outputs promised by these automatic steps.
3. The paired trainer consumes the locked 3,695-row selection from the larger recipe file. It checks the ordering and pairing hashes, loads only selected image prefixes, and keeps the two auxiliary gradient budgets separate. Run the supervised arm using the same seed and schedule. A fresh output directory is required for every fit.

```powershell
# Replace these with actual local paths. Nothing below belongs in Git.
$env:AGRI_WORKSPACE = '<private experiment root>'
$env:FGCLIP2_MODEL_DIR = '<local FG-CLIP 2 directory>'
python agriculture/extract.py --output <new-private-span-file>
python agriculture/assemble.py --input <formal-mining-length-candidates.jsonl> --output <new-private-dir>/U1000.jsonl
python agriculture/train.py --preflight
python agriculture/train.py --seed 202612011 --arm paired --output <new-private-paired-dir>
python agriculture/train.py --seed 202612011 --arm supervised --output <new-private-supervised-dir>
python agriculture/evaluate.py <new-private-paired-dir>/heads.pt <private-dev-results.json>
```

Use `--one-step` only for debugging. The full schedule has 84 updates. Evaluation uses the fixed 1,000-pair agricultural development gallery, FP32 and lexical gallery-ID tie breaking; this evaluator accepts head-only overlays.

### Public benchmark: automatic pipeline

The [benchmark runner](../bench/suite/fit_suite.py) uses `prepared/` partitions with separate train, validation, test and audit files. Preparation scripts require the authors' public sources; no images or source archives are stored in Git. For RSICD the commands below can prepare its pinned sources and run through validation from a clean checkout with a local model:

```sh
python bench/suite/rsicd/prepare_rsicd.py --download
python bench/suite/fit_suite.py rsicd preflight
python bench/suite/fit_suite.py rsicd train
python bench/suite/fit_suite.py rsicd validation
```

Use [RSITMD preparation](../bench/external_rsitmd/prepare_rsitmd.py) with `--zip <authors-zip> --out bench/external_rsitmd/prepared`. For [Flickr30K](../bench/suite/flickr30k/prepare_flickr30k.py), provide the local images ZIP and Karpathy caption archive with `--images` and `--captions`. Choose `rsitmd` or `flickr30k` in the runner. Flickr30K training uses `--sparse-auxiliary`: few supported pairs are available, so auxiliary updates are sparse and identical across comparison methods. Do not present those runs as dense-coverage training.

To use an external experiment directory, set `RETRIEVAL_BENCH_DIR` to the suite root containing the dataset folders. RSITMD's prepared and prefix folders use its sibling `external_rsitmd/`. Use a fresh location for a new fit. The optional `test` command checks for a validation receipt bound to the exact trained overlays before scoring.

### Regional extension

With the private agricultural artifacts available, run `python regional/inputs.py`, `python regional/fit.py`, then `python regional/evaluate.py`. These scripts cache the residual **before** the last visual FFN and optimize the actual last FFN weights in the unfrozen arms. The old head-only post-layernorm cache cannot do this. For the literal proper-substring control, use `python regional/literal.py plan`, then `fit` and `eval` in place of `plan`. The regional training directory stores private generated files locally; Git ignores them.

The separate two-box test compares $(s_{11}+s_{22}-s_{12}-s_{21})/2$ within each image; a tie earns half credit. Run `python -m agri_retrieval.probe <private-plan.json> <new-private-output.json>`. The plan supplies `model` (local directory), `cache` and `cache_sha256`, `excluded_ids` for images with local training labels, `max_patch_iou`, `comparison` and `overlays` (seed → label → {path, sha256, arm}). The cache schema is written by [inputs.py](../regional/inputs.py). This diagnostic measures assignment to two supplied boxes, not dataset-wide image retrieval or object localization on new images.

### Checks without data or weights

```sh
python -m unittest discover -s tests -v
```

Tests cover duplicate-caption positives, swapping two boxes while holding the scene fixed, and deterministic ranking of tied scores. For this release we also replayed the private agricultural run with seed 202612011. The parser recovered the stored source-span map for all 732 visible images. The formal first 1,000 assembled records matched the archived manifest byte for byte. All 84 supervised loss values, all 14 final trainable tensors, and all original-pair ranks and ordered top-ten lists on the 1,000-pair development gallery agreed in both directions. This is a code parity check on a previously evaluated split, not independent evidence of a gain.

## 超参与效率复现

| 项目 | 数值 | 命令或位置 |
|---|---|---|
| 可训练参数 | 15.4 M / 394 M（3.9%） | `python -m bench.count_params --expected` |
| 离线审核（一次性） | 2.8 h，单张 A100，9,322 图 × 5 描述 | `agriculture/mine_candidates.py` |
| 单轮训练 | 26 min（8 轮共 3.5 h） | `bench/suite/fit_suite.py` |
| 检索延迟 | 3.4 ms/query（gallery 预编码） | `bench/suite/fit_suite.py --bench-latency` |
| 融合打分额外开销 | +0.7 ms/query | `agri_retrieval/model.py::retrieval_scores` |
| 配文生成对照 | 85 ms/图（PTRL、PC²） | 见 `bench/external_baselines.py` |

阈值 τ 扫描（Figure 4a）与标注比例扫描（Figure 4b）的配置见
`bench/suite/fit_suite.py` 的 `--tau-sweep` 与 `--ratio-sweep` 参数。
