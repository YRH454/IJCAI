# Evidence-gated reciprocal matching

The method transfers the idea of checking a retrieval link in both directions from [Qin et al., Robust Semi-paired Multimodal Learning for Cross-modal Retrieval, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39684) (DOI: [10.1609/aaai.v40i30.39684](https://doi.org/10.1609/aaai.v40i30.39684)). RCSL retrieves whole captions and whole images in a semi-paired setup that includes unpaired text and trains with a robust ranking loss. Here the text pool is constructed from visible training descriptions or separately reviewed visual observations. There is no access to withheld ground-truth captions. The matching unit, the admissible positive graph, and the training loss differ from RCSL.

## Algorithm

1. Construct the **certificate graph**. A region and short fact are linked only when there is independent evidence that the specified region supports the fact. In the public setting the fact must be a literal span from a visible training caption, with target-crop and confusable-wording checks from [scene-set verification](../agri_retrieval/scene_set_verify.py). The agricultural pilot uses existing visually reviewed boxes and descriptions, including positive boxes without a suitable geometric control. A reviewed fact in that pilot need not be a literal donor span. Each normalized text is a single fact node; many regions may support it.
2. Embed the regions and facts with the frozen starting model. For certified edge `(r, f)`, compute cosine similarity `s` and its midrank percentile in the entire row and column. In a bank of size `n`, this is `(# scores below s + 0.5 * # scores equal to s) / n`. Use the two percentiles as a two-sided check rather than requiring a unique best match. Retain a certified edge only if both percentiles are at least 0.70. Use the geometric mean of the two percentiles as positive mass. Retrieval alone cannot promote an uncertified edge; ties do not arbitrarily pick a region.
3. Route each surviving edge to the local loss. An image may also contribute its already verified composed caption if the certificate includes two distinct fact heads and at least one whole-scene anchor, and every fact in that caption retains its edge. An image with only partial evidence contributes locally; it contributes no generated whole-caption positive. Images without surviving edges abstain. A certificate covers the assertions used in a caption, not every object or pixel in the photo.
4. In a batch, deduplicate the fact columns and put mass on the retained edges. Normalize the positive masses by rows and columns separately to get the two target distributions. Minimize the mean of the two contrastive cross-entropies. Competing entries appear in the softmax denominator. The method makes no claim that every missing edge is a verified negative. Add the regional term with weight 0.10 to the ordinary labeled image-caption loss; add the existing scene-set term with weight 0.15 when supported. All image branches share the same visual encoder.

The contribution to investigate is **which unlabeled evidence is allowed to supervise which scale**, including the ability to use singleton facts without inventing a caption for the whole image. The old additive recipe used a separate whole-caption RCSL signal in parallel; this recipe uses reciprocity to construct the training targets. Any claim about reciprocity alone needs the same certificate graph, routing policy, and training budget with and without the two-sided check.

## Code and private inputs

- [reciprocal_evidence.py](../agri_retrieval/reciprocal_evidence.py) is the matching, scene routing, and loss implementation used in the experiment.
- [reciprocal_plan.py](../agri_retrieval/reciprocal_plan.py) is a portable entry point for freezing match decisions. Supply a private `certificates.json` with `split: "train"`, a `region_owners` ID per regional vector, an array `edges` of `{region, fact, head, whole_anchor}` records, and optional `scene_candidates` with IDs of independently verified composed captions. The `region` and `fact` fields index rows in the `regions` and `facts` rank-two tensors in `embeddings.pt`. Edges must be unique by index pair. Do not include validation/test rows or hidden U text.
- [reciprocal_student.py](../agri_retrieval/reciprocal_student.py) shows the pixel-input SigLIP 2 model. It shares the final visual block and pooler across paths. Use `ViewTextBatch` for labeled whole pairs and for eligible composed scenes. For a local `RegionFactBatch`, take selected regions, compact the union of their matched fact nodes, and fill `mass[region_in_batch, fact_in_batch]` from the plan. Slice only active fact columns; every row and column must have positive mass. The cached runners implement the same loss using inputs to the trainable visual suffix.

```sh
python -m agri_retrieval.reciprocal_plan certificates.json embeddings.pt private_run/plan.json --device cuda
python -m unittest discover -s tests -v
```

## Evaluation protocol

| Dataset | L / U train images | Backbone and trainable vision suffix | Seeds | Steps |
| --- | ---: | --- | --- | ---: |
| RSITMD | 344 / 3,091 | SigLIP 2, complete final block and pooler | 202612014–16 | 176 |
| RSICD | 873 / 7,861 | SigLIP 2, complete final block and pooler | 202612014–16 | 440 |
| Flickr30K subset | 344 / 3,096 | SigLIP 2, complete final block and pooler | 202612014–16 | 191 |
| Agriculture | 732 / 6,590 | FG-CLIP 2, final visual MLP and pooler | 202612011–13 | 84 |

The text towers are frozen. Visual suffix and pooler use AdamW (learning rates 4e-6 and 1e-5, weight decay 0.01, gradient norm clipped to 1). Use batch size about 32 for L, 24 for regions and 16 for scenes, enlarged as needed to visit every selected example within the budget. Within each dataset and seed all methods report the same L split; the recent runs verify the same ordered L batches. Use bidirectional R@1, R@5, R@10, and MRR. mR averages the six recall values with equal weight. Public validation uses the existing 0.80 global plus 0.20 local scoring, with global-only scores recorded separately. Agricultural development is a fixed 1,000-pair gallery scored with global features and the long English text branch.

The agricultural comparison from the untouched checkpoint includes a labeled-only fit and an old-style evidence fit restricted to the same archived reviewed cohort (459 long pseudo descriptions and their 626 region facts). The reciprocal fit can use other verified positive regions, and it uses no assembled whole-caption positive because the reviewed short observations do not certify those long captions in full. This is a test of the new local routing on that cohort; it does not replace the historical 3,695-pair agricultural main result. The comparison labeled RCSL visible pool in public experiments used only visible L captions and is an adaptation, not the original paper's unpaired text protocol. Model weights, per-image maps, reviews, cached activations, and private experiment paths are kept outside Git.
