# Candidate evidence in semi-supervised retrieval

This code ports the candidate selection, loss routing, and gradient-combination rules from the completed experiments. The inputs are local training manifests, model features, proposals and certificates. No original images, per-image annotations, model checkpoints or experiment outputs are included.

The common starting point adapts [RCSL (Qin et al., AAAI 2026)](https://doi.org/10.1609/aaai.v40i30.39684). RCSL's semi-paired formulation has an unpaired text set. In this image-only adaptation, the only available whole texts are the visible labeled training captions. An independently sampled caption from that pool is assigned to each U image for the uniformity pool. It is neither a positive label nor the withheld description. The pseudo positives are mined separately in both directions after warmup. This is a protocol adaptation, not an official reproduction.

## Architecture for the figure

```mermaid
flowchart LR
    L[Visible L image-caption pairs] --> Base[Supervised ranking and alignment]
    L --> LT[Visible caption embeddings]
    U[Unpaired train images U] --> UT[Whole-image embeddings]
    LT --> S[Bidirectional cosine mining]
    UT --> S
    L --> A[Literal spans from visible captions]
    U --> B[U crop proposals and frozen FG-CLIP 2 scores]
    A --> C[Independently certified crop-span evidence]
    B --> C
    S --> Top[Original whole-caption top-1]
    Top --> R[Routing variant: preserve pair and split its loss budget]
    C --> R
    R --> Global[Whole image-caption robust loss]
    R --> Local[Region-span robust loss]
    S --> K[Guided variant: rerank near-tied top-5]
    C --> K
    K --> Plain[Unchanged whole image-caption robust loss]
    Top --> Plain
```

Show the guided and routed paths as alternatives. The original RCSL adaptation follows `top-1 → unchanged whole image-caption robust loss`. The regional stage verifies text for the specified region. It does not check the remaining content of a candidate sentence. The separate [evidence-gated reciprocal graph](reciprocal-evidence.md) matches certified region–fact edges; it does not select a whole RCSL candidate.

In the public experiments, whole images and regions share the same SigLIP 2 vision encoder. Train the complete final visual block and attention pooler; freeze the rest including the text tower. The offline verifier is frozen FG-CLIP 2, independent of the trainable student. Reranking is part of training-time mining. Evaluation separately records global scores and global plus local inference scores; the training-time chooser does not run on evaluation galleries.

## Code map

| Step | Implementation | Output |
| --- | --- | --- |
| License caption atoms | [`find_literal`](../agri_retrieval/rcsl_candidates.py) | Non-overlapping original spans; keep the longest span per head. Adjacent atom pairs may license an explicit relation. |
| Verify crops offline | [`certify`, `claim_weights`](../agri_retrieval/rcsl_claim_bank.py) | Per U image and phrase: strongest certified box and confidence. First check crop score, spatial control, and parent/rival wording; require pixel color support if applicable. Reuse only independently checked certificates with a visible donor. |
| Mine pseudo pairs | [`VisiblePoolStep`, `CandidateSelector`](../agri_retrieval/rcsl_training.py) | U-to-visible-caption and visible-caption-to-U choices. Warmup uses rank, alignment, and uniformity; refresh both pools every eighth of training starting at five eighths. |
| Score candidate support | [`verdict`, `choose`](../agri_retrieval/rcsl_candidates.py) | Consider candidates within 0.020 cosine of top-1 (at most 5 total). Demand greater supported mass and a supported claim absent from top-1's support set. Switch only if `0.65 × Δmass + 0.35 × Δcoverage − 8 × cosine_gap > 0.24`. |
| Route fixed pairs | [`decide`, `robust_pairs`, `robust_regions`](../agri_retrieval/rcsl_routing.py), [`EvidenceRouter`](../agri_retrieval/rcsl_training.py) | Compute the supported fraction of content token positions. Adjust diagonal residual weights; spend any local mass on the verified region–span graph. Denominators stay intact. |
| Add parallel evidence (hybrid arm) | [`additive_auxiliary`, `merge_auxiliary_gradients`](../agri_retrieval/rcsl_training.py) and [scene/region alignment](../agri_retrieval/model.py) | Add the independently verified scene and region gradients (0.15/0.10 × labeled batch size). Cap their combined norm at 25% of the base RCSL gradient norm before ordinary clipping. No modification to mining. |

The guided version validates left/right/above/below. The adjacency extension also handles near/beside/next to/adjacent to by normalized box geometry, and requires confidence ≥0.65 at both endpoints of every relation. The earlier axis-only version has no separate 0.65 endpoint condition. Both use the same archived tie handling. A generic term shared semantically by two candidates can still favor one candidate if literal extraction/crop support differs. Deciding whether the claim actually distinguishes the two sentences is future work.

For the routed version, unchanged U matches with unknown evidence receive mass `(global=1, local=0)`. If the original candidate is partly supported, assign `(1 − 0.30c, 0.30c)` where `c` is content-position coverage; share the local part equally among the matched facts. Full coverage with two heads and a whole-scene anchor yields `(1.10, 0)`. An explicit negation of an independently verified whole-scene anchor yields `(0.50, 0)`. Missing evidence never establishes a conflict. L pairs retain mass 1. The robust global loss sums `(1 − paired softmax probability)` in both directions at temperature 0.03. The analogous local loss uses the sum of probability on verified positive edges for each endpoint.

## Running the core

```sh
python -m agri_retrieval.rcsl_example guided
python -m agri_retrieval.rcsl_example adjacency
python -m agri_retrieval.rcsl_example routed
python -m unittest discover -s tests -v
```

The synthetic example runs forward and backward. For local training, initialize [`VisiblePoolStep`](../agri_retrieval/rcsl_training.py) with the visible caption vectors and the size of the U pool. Implement callbacks for the full image pool (no gradients during mining), indexed U images, and, if routed, indexed region and frozen phrase vectors. Pass unit-normalized features; image callbacks must share the same student parameters. Use `configure_last_vision_block` for the trainable suffix. Offline proposal generation and scoring happen before this call: feed normalized `xyxy` boxes (first row is the full image), frozen cosine scores, prompt-column indexes, licensed span IDs, and independently verified prior certificates into `certify`. For routing, pass the independently verified literal-span edges including their whole-anchor flag, rather than treating every retained candidate crop as a whole-image anchor. Keep private IDs and split manifests aligned; do not read held-out captions or use evaluation images to build the bank.

The matching experiments use a fixed 10% L split, validation galleries, and three training seeds. The last-block convention uses separate AdamW learning rates `4e-6` and `1e-5` for the block and pooler, weight decay `0.01`, and gradient norm clip `1`. Candidate selection and routing were tested separately on RSITMD and RSICD. The additive variant was also tested on the Flickr30K subset. These experiments establish the comparison protocol; they do not show a consistent additional gain from every evidence variant over the visible-pool baseline.
