# Newest multimodal masking (2025 to 2026): guided masks beat random ones in pre-training from scratch, semantic latent targets have replaced pixels, and masking has spread into post-training for dense features

Date: 2026-12-02 (Amsterdam). Research-loop step 3, phase 1 of the multimodal masking search. Depth: deep. Budget used: 37 of 40 web searches, 20 of 20 page fetches (17 read; 3 arXiv API calls returned HTTP 403). Marks: **[full]** main text or main tables read; **[abstract]** abstract page read; **[snippet]** search snippet only; **[meta]** existence and venue checked, content not read. "Our reading:" marks opinion. This note extends `2026-11-23_masking_by_design.md` (families 1 to 5, its 36 queries) and `2026-10-03_lever_review.md` (sections 3.1 and 3.4). Papers covered there are cited by name only. The list of open gaps and the idea seeds are in a private companion note.

**arXiv ids.** The arXiv API (`export.arxiv.org/api/query`) refused every call (HTTP 403). Fifteen ids were checked through their arxiv.org/abs pages instead: 2503.17080, 2507.22264, 2508.04942, 2509.21650, 2512.06281, 2512.10942, 2602.21472, 2603.22953, 2603.26211, 2605.03245, 2605.14530, 2607.23531, 2610.07689, 2611.15238, 2611.31677. All other ids come from search results and are **unchecked**.

**Corrections after phase 2 (2026-12-02).** Phase 2 (`2026-12-02_multimodal_masking_full_map.md`) corrects three points of this note. The text below is left as first written.
- Section 1: the "+1.2 ImageNet points over CLIP" for FLIP ([snippet]) matches none of FLIP's tables. FLIP's gain at LAION-400M scale comes from the larger batch that masking allows. At an equal batch, 50% masking is level with CLIP (68.5 against 68.6).
- Table 1: CLIP-PGS's baseline rows repeat Wei et al. (CVPR 2024) to the decimal. The CC12M loss of FLIP against CLIP is therefore one result, not an independent reproduction.
- Section 3: masked fine-tunes of a pretrained CLIP that report retrieval do exist: MACCO (ACL 2026; a 0.4% retrieval drop [snippet]), IRRA (CVPR 2023, text-to-person retrieval) and MASCOT (2023, video-text retrieval).

## Summary

1. **How the mask is chosen (Q1).** The newest image-text work picks patches with edges, clusters or text relevance. Measured against random masking at the same compute, the gains are a few points, and only in pre-training from scratch. CLIP-PGS (CVPR 2025) gains 4.6 points of averaged zero-shot accuracy over FLIP at the same 0.5 times training time on CC12M. No 2025 to 2026 paper tests a guided mask while fine-tuning a pretrained CLIP for retrieval.
2. **The same reproduction disagrees with older papers.** At CC12M scale, FLIP's random masking falls below plain CLIP (ImageNet zero-shot 34.4 against 36.1). FLIP reported a gain over CLIP at LAION-400M scale. A-CLIP also falls below CLIP on ImageNet in this reproduction. Attention masking and cluster masking both lose compositional accuracy (SugarCrepe).
3. **What the masked part must predict (Q2).** Semantic latent targets have replaced pixels: DINOv2 features (SALM), the model's own LLM latents (LaVer), caption-conditioned I-JEPA features (TC-JEPA), text embeddings (VL-JEPA). Clean head-to-head target tests in image-text training are still missing. The only 2025 head-to-heads are unimodal: CLIP-feature targets beat pixel targets by about 1.2 to 1.6 ImageNet points. A 2026 analysis argues that latent targets fail for masked text, because a masked span has several valid fillings.
4. **Masking beyond pre-training (Q3).** Masking now appears in post-training CLIP alignment (SALM), prompt learning (ProMIM), compositional fine-tuning (MACCO, in the earlier note) and MLLM instruction tuning (ROSS, LaVer). The best-measured case is SALM: ImageNet-only latent masked modelling lifts CLIP's linear-probe ADE20K from 36.96 to 42.83 mIoU and leaves zero-shot ImageNet about level (76.55 to 77.21). No fine-tuning paper reports retrieval on multi-positive metrics.
5. **Claimed benefits and harms (Q4).** The claims are dense prediction, zero-shot accuracy, efficiency and compositionality; a few papers claim robustness. Baselines are mostly the authors' own reruns, one seed. We found no training-side work on calibration or output diversity in image-text masking. Documented harms: random and attention masking below CLIP at small scale; compositional losses for attention and cluster masks; unstable worst-group accuracy under inference-time masking of compressed CLIP (relative changes from +82.5% to −100% [snippet]).
6. **Masked diffusion vision-language models since 2026-11-23 (Q5).** One new paper: CD-APC (2026-11-23), a training-free commit rule. Its diagnostic is that nearly nine in ten high-confidence commits do not depend on the image. No training-side mask design appeared after 2026-11-23. The one training-side mask design we found from 2026 is a hybrid linear-plus-deterministic schedule for GUI grounding (CVPR 2026; up to +6.1 step success rate points over a linear schedule).
7. **Theory (Q6) and other modalities (Q7).** New theory is thin. R²MAE (NeurIPS 2025) shows that a random mask ratio per sample beats the best fixed ratio, in a linear model and in practice. The "JEPA paradox" (2026, preprint) explains why latent prediction collapses for masked text. No theory of the cross-modal case appeared. Video and 3D bring transferable designs: text-relevance masks, keep-one-token-per-cluster masks, learned masks with a reward, and Dirichlet token budgets across modalities (4M).

## 1. How the mask is chosen (Q1)

**Conclusion.** In 2025 to 2026 image-text work, a mask that preserves salient or edge regions and grows over training beats random masking at the same compute, but the evidence comes from one pre-training study at CC12M scale. Text-guided masks are common in video and medical imaging, rarely in image-text CLIP training. Learned and adversarial masks did not appear in 2025 to 2026 image-text work under our queries.

**Edge- and transport-guided masking (CLIP-PGS).** Pei et al. (CVPR 2025) pre-select candidate patches, keep object regions with a Sobel edge mask, and refine the choice with optimal-transport normalisation. The mask ratio grows during training; the ablation favours a low starting ratio of about 0.05 [full: main table and setup]. Setting: ViT-B/16, CC12M, 32 epochs, batch 4,096, one run per cell. Table 1 gives the numbers.

**Table 1. CLIP-PGS's main table (CC12M, ViT-B/16; Pei et al. 2025, read from the paper's HTML).**

| Method | Train time vs CLIP | Zero-shot avg, 17 sets (%) | ImageNet zero-shot (%) | COCO image-to-text R@1 | SugarCrepe avg (%) | ImageNet robustness avg (%) |
|---|---|---|---|---|---|---|
| CLIP | 1.0× | 35.1 | 36.1 | 34.6 | 64.5 | 31.0 |
| FLIP (random, 50%) | 0.5× | 33.0 | 34.4 | 32.6 | 66.0 | 28.7 |
| A-CLIP (attention) | 1.1× | 35.9 | 35.2 | 33.7 | 63.2 | 30.3 |
| E-CLIP (cluster) | 0.6× | 36.9 | 36.3 | 34.3 | 60.2 | 31.3 |
| CLIP-PGS, ratio 0.5 | 0.5× | 37.6 | 38.0 | 35.2 | 64.6 | 31.6 |
| CLIP-PGS, ratio 0.3 to 0.5 | 0.6× | 39.5 | 38.6 | 36.0 | 67.9 | 32.9 |

- At equal time (0.5×), the guided mask beats random by 4.6 points on the zero-shot average and 2.6 COCO R@1 points.
- **Contradiction, shown.** FLIP reported +1.2 ImageNet points over CLIP at 50% masking on LAION-400M (FLIP paper, [snippet] in this session). Here FLIP is 1.7 points below CLIP. A-CLIP reported its attention view above full-image CLIP (lever review, section 3.4). Here it is below CLIP on ImageNet and above on the 17-set average. Our reading: the sign of a masking gain depends on data scale and recipe; a reproduction under one recipe does not settle which is right.

**Cluster-wise masking in video (ClusterSTM).** Zhuang et al. (CVPR 2026) cluster the tokens of each frame and keep, per cluster, the token with the highest temporal density [abstract]. The abstract claims state of the art among efficient video-language models; no numbers. Wei, Pan, Owens (CVPR 2024; earlier note) is the image-text precedent.

**Text-guided masking.** STM (Wu et al., CVPR 2025) masks video tokens across adjacent frames with guidance from a text-aligned teacher; 30% is best [snippet]. Text-Guided Video MAE (ECCV 2024) masks the regions most related to the caption; +1.3 points on Kinetics-400 fine-tuning over motion-guided masking [snippet]. Medical work (Mask What Matters, earlier note) uses prompts to localise masks. Fix-CLIP is said to mask image tokens aligned with short captions; SmartCLIP (CVPR 2025) is said to learn a text-conditional mask over feature channels. Both claims come only from a snippet of DeBias-CLIP's related work: SmartCLIP's abstract [abstract] does not mention a mask.

**Word-level text masking.** Liang and Larson (WACV 2026; earlier note) remains the only image-text study of which caption words to mask. Its later versions add an analysis: a masking strategy's success tracks how it shifts the word-frequency distribution of the training text [snippet].

**Ratio schedules and curricula.** The evidence points in opposite directions by modality.
- Images, easy to hard: CBM (2024) grows the patch-mask ratio by saliency [snippet]; CLIP-PGS's best start is a near-zero ratio.
- Text, hard to easy: TIACBM (Findings of ACL 2025) finds a cyclic, decaying ratio better than its easy-to-hard reverse [snippet]; a concept-curriculum MLM paper finds the opposite [snippet].
- Random per sample: R²MAE (Dong, Wang, Kluger, NeurIPS 2025) draws a random ratio for each sample and beats the best fixed ratio across vision, language, DNA and single-cell models [abstract]. Unimodal; flagged as transferable.
- No image-text paper scheduling both modalities' ratios was found.

**Learned or adversarial masks.** None in 2025 to 2026 image-text training under our queries. In 3D, KR-MAE (AAAI) learns a masking module by reward [snippet]. ADIOS (2022) remains the anchor.

**Our reading:** the field still lacks a same-compute comparison of mask choices for a pretrained CLIP that is being fine-tuned, which is the setting where most practitioners use masking.

## 2. What the masked part must predict (Q2)

**Conclusion.** The newest work predicts semantic latents, not pixels: a frozen self-supervised teacher's features, an EMA teacher's features, the model's own LLM latents, or a text embedding. No 2025 to 2026 paper compares pixel, feature and token targets in one image-text recipe. A 2026 analysis says latent prediction breaks for masked text with several valid fillings.

**Frozen-teacher features.** SALM (Li et al. 2026, preprint) masks 75% of a frozen DINOv2 ViT-L/14's patch features. A cross-guided adapter rebuilds them from CLIP's unmasked features [full: main text up to the appendix]. The ratio ablation favours 75%: lower ratios allow local interpolation; full masking loses spatial anchors. SALM-Self uses CLIP's own sixth layer and an EMA teacher instead.

**EMA and distilled features.** SigLIP 2 (2025) replaces 50% of patch embeddings with mask tokens and matches a teacher's features at those places [snippet]. MaskedCLIP (2025, medical, preprint) predicts EMA-encoder features in CLIP space with a cosine loss [snippet]. CLIP-SDMG (Knowledge-Based Systems 2025) uses masked generation in both towers for CLIP distillation [snippet]. TIPSv2 (CVPR 2026; earlier note) supervises both visible and masked tokens.

**LLM latents inside MLLMs.** LaVer (Li et al. 2025, preprint) rebuilds masked vision tokens in the LLM's joint latent space, with next-token prediction alongside [abstract]. The abstract claims more attention to vision and gains on dense tasks; no numbers. ROSS (ICLR 2025) denoises pixel or VAE/VQGAN latents of the input image from the LMM's outputs [snippet]. Ross3D and Reg3D carry this to masked 3D views and geometry features [snippet].

**Caption-conditioned features.** TC-JEPA (Huang et al., ICML 2026) conditions I-JEPA's predictor on caption tokens through sparse cross-attention. The stated reason is that uncertainty at masked positions blocks semantic learning; captions reduce it [abstract]. Per a snippet, several captions are processed one at a time and their outputs are max-pooled, and it is more robust to the masking strategy than I-JEPA [snippet; not in the abstract].

**Text embeddings as targets.** VL-JEPA (Chen et al. 2025, preprint) predicts the continuous embedding of the target text, not its tokens [abstract]. In a controlled comparison with token-space training (same encoder and data) it does better with 50% fewer trainable parameters. Selective decoding cuts decoding operations by 2.85 times. The abstract does not mention masking.

**Head-to-head comparisons (all unimodal, all [snippet]).**

| Study | Pixel target | CLIP-feature target | Setting |
|---|---|---|---|
| DeepMIM (WACV 2025), MAE baseline | 82.6 | 83.8 | ImageNet-1K top-1 (%) |
| DeepMIM, with deep supervision, 1,600 epochs | 84.0 | 85.6 | ImageNet-1K top-1 (%) |
| Masked channel modelling (Entropy 2025), ViT-S | 77.82 | 79.26 | ImageNet-1K (%) |

**Contradiction, shown.** The "JEPA paradox" (Dinh and Vo 2026, preprint) argues that squared-error latent prediction needs "conditional concentration". Images have it through spatial continuity; masked text does not, because valid fillings do not share a centre [abstract]. Matched image and text JEPA runs show variance growth, effective-rank loss and cosine collapse on the text side, over five data seeds [abstract; no numbers]. VL-JEPA predicts text embeddings and works. Our reading: the two do not conflict head-on, since VL-JEPA predicts a whole answer conditioned on image and query, not masked spans. Whether text latents collapse when the image admits several readings is untested.

## 3. Where in training masking is used beyond pre-training (Q3)

**Conclusion.** In 2025 to 2026, masking spread into post-training and adaptation, mostly as a learning signal for dense or fine-grained features. As token dropping for efficiency it stays a pre-training device. No paper in this search fine-tunes a pretrained CLIP with a masked loss and reports COCO retrieval, so the earlier notes' gap stands.

**Post-training alignment of CLIP.** SALM trains the CLIP image tower on ImageNet-1K images only (no text; 4 epochs, batch 16, learning rate 1e-5). The text tower is frozen, and a regulariser keeps the image-text alignment [full]. Results against CLIP ViT-L-class baselines and two other fine-grained CLIP methods:

| Metric | CLIP | KUEA | un2CLIP | SALM |
|---|---|---|---|---|
| Zero-shot ImageNet (%) | 76.55 | 76.97 | 71.25 | 77.21 |
| Zero-shot average, 11 sets (%) | 67.35 | 67.95 | 66.00 | 69.25 |
| Linear-probe ADE20K (mIoU) | 36.96 | 36.38 | 37.46 | 42.83 |
| Linear-probe VOC2012 (mIoU) | 69.81 | 69.02 | 71.64 | 77.15 |

Its retrieval numbers sit in an appendix we did not read.

**Prompt learning.** ProMIM (Bui et al., ACM MM 2025 LAVA workshop) adds masked image modelling to conditional prompt learning (CoOp, CoCoOp) and claims better zero- and few-shot generalisation at negligible cost [abstract; no numbers].

**Compositional fine-tuning.** MACCO (ACL 2026) masks text and image tokens and uses masked inputs as soft negatives (earlier note: 66.1 to 68.2 on compositional benchmarks).

**Instruction tuning of MLLMs.** ROSS and LaVer (section 2). Masking here is a learning signal on visual outputs; no efficiency claim.

**Distillation.** CLIP-KD (CVPR 2024) found plain feature mimicry with MSE best, and a masked-input variant no better [snippet]. No 2025 to 2026 paper on masked distillation into a small CLIP student was found.

**Token dropping against learning signal.** FLIP, CLIP-PGS and ClusterSTM drop tokens to save compute; the mask choice then decides accuracy at fixed time (Table 1). SALM, TIPSv2, LaVer and TC-JEPA use masking as a learning signal and pay extra compute. Our reading: the two uses are rarely separated in one paper. CLIP-PGS shows the selection rule matters at fixed compute. Nobody isolates "fewer tokens per step" from "a harder prediction".

**Inference-time masking (out of training scope, cited for harm).** "When Masking Helps or Hurts Robustness in Compressed CLIP" (2026; NeurIPS 2026 per a search result, unverified) masks backgrounds at test time. Worst-group accuracy swings from +82.5% to −100% relative over 8 benchmarks. A label-free sign test, the Spurious Inversion Metric, predicts the direction on all 8 [snippet]. Test-time masked consistency appears in medical adaptation [snippet].

## 4. Which benefits are claimed, against what, and where masking does not help (Q4)

**Conclusion.** The claims are concentrated on dense prediction, zero-shot accuracy and efficiency. Baselines are mostly the authors' own reruns at one seed; strong external baselines are rare. Retrieval appears only in pre-training papers; multi-positive retrieval metrics appear nowhere. Calibration and output diversity are not trained for with masking in image-text work.

| Benefit | Newest evidence | Baseline quality | Harm or no gain reported |
|---|---|---|---|
| Retrieval (COCO, Flickr) | CLIP-PGS: +1.4 COCO I2T R@1 over CLIP, +3.4 over FLIP | own reruns, one run | FLIP −2.0 and A-CLIP −0.9 COCO I2T R@1 below CLIP (same table) |
| Zero-shot classification | CLIP-PGS +4.4 avg; SALM +0.66 ImageNet | own reruns; SALM also against KUEA and un2CLIP | FLIP −2.1 avg below CLIP |
| Dense prediction | SALM +5.87 ADE20K mIoU; LaVer, TIPSv2 claims | SALM against two published methods | none found |
| Compositionality | CLIP-PGS +3.4 SugarCrepe; MACCO (earlier note) | own reruns | A-CLIP −1.3 and E-CLIP −4.3 SugarCrepe below CLIP |
| Robustness | CLIP-PGS +1.9 ImageNet variants | own reruns | FLIP −2.3; inference masking unstable (compressed CLIP) |
| Calibration, uncertainty | training-side: none found | — | — |
| Output diversity | image-text training: none found | — | text masked diffusion only (earlier note) |

Units: percentage points (accuracy, R@1), mIoU points. Differences computed from Table 1 and SALM's table above.

- **Calibration and diversity.** Uncertainty-Guided Dropout Decoding (NeurIPS 2025) ensembles masked visual contexts at decoding to cut hallucination [snippet]. It is inference-time. Caption diversity as an uncertainty signal (2505.11804) does not mask [snippet].
- **Language-prior reliance.** A 2026 encoder report (NeoMME, preprint) finds that at 90% text masking, page images help recover masked text by 38.4 to 40.5 percentage points [snippet]. This repeats the earlier note's point: low text-mask ratios let text fill the gap.

**Our reading:** the masked objectives' strongest 2025 to 2026 evidence is for dense features, not for global retrieval. That agrees with Weers et al. (2023) and with the earlier notes' small COCO gains.

## 5. Masked diffusion vision-language models since 2026-11-23 (Q5)

**Conclusion.** One new paper since 2026-11-23, training-free. No new work designs the training mask. Older 2026 work, not in the earlier note, designs the decoding mask often and the training mask once.

- **New since 2026-11-23.** CD-APC, "Look Before You Commit" (Hu et al., submitted 2026-11-23, preprint) [abstract]. Confidence cannot tell whether a token comes from the image or the language prior; nearly nine in ten high-confidence commits do not change with the image. It commits a token only when it passes two gates, model acceptability and contrastive concentration on visual evidence, with a per-step "inverse window". Gains on two backbones and five benchmarks; no numbers in the abstract.
- **Not mask design, though November-dated.** MD-Drive (2611.15238, 2026-11-11, preprint): masked diffusion for driving plans, +29.7% over its unoptimised model; the abstract does not describe the mask [abstract].
- **Training-side mask design (2026).** Kumbhar et al. (CVPR 2026) adapt LLaDA-V to GUI grounding with a hybrid of linear and deterministic masking for bounding-box structure: up to +6.1 step success rate points over linear masking [abstract]. LaViDa's complementary masking (two copies with disjoint masked spans, so every answer token gets a loss) is a training design [snippet]. Bethune et al. (2026, preprint) study noise schedules and modality mixing in a tri-modal masked diffusion model trained from scratch (3B parameters, 6.4T tokens); their findings were not in the abstract [abstract].
- **Decoding-side mask design (2026, all training-free).** Visual-confidence remasking (Findings of EMNLP 2026) [snippet]; Thinking Diffusion's visual reasoning guidance (2604.05497) [snippet]; ST-Veto (2607.17884; up to 9% [snippet]); Mask Prior Suppression for drift toward a shared mask-token direction (2605.14530) [abstract]. In text only, Where-to-Unmask (2602.09501) learns the unmasking order from oracle orders [snippet].

Our reading: the 2026 decoding papers all repair one failure, commits driven by the language prior. That is the diffusion version of the cross-modal asymmetry in section 4.

## 6. Theory and analysis since 2025 (Q6)

**Conclusion.** Beyond the earlier note's theory list, we found two analyses that bear on mask design and one on targets. No theory of masking across two modalities appeared.

- **R²MAE** (NeurIPS 2025) [abstract]: mask-based pre-training is modelled as test risk in high-dimensional minimum-norm linear regression. A random ratio per sample captures several scales and beats the best fixed ratio, in theory and across four data types.
- **JEPA paradox** (2026, preprint) [abstract]: three conditions (predictability, non-collapse, low conditional variance) for latent prediction; text fails the third. The paper concludes that text objectives must "preserve multiple plausible completions".
- **TC-JEPA's argument** [abstract]: uncertainty at masked positions limits semantic learning; side information (a caption) lowers it. Empirical, not proved.
- **Word-frequency account** of text masking (Liang and Larson, later versions) [snippet].
- **Lateral.** CoMM (ICLR 2025) frames multimodal contrastive learning with masked augmentations through partial information decomposition [snippet]. SmartCLIP (CVPR 2025) gives identification conditions for aligning text and image at several granularities [abstract]; its link to masking is snippet-only. A 2026 preprint on orthogonalised contrastive learning with asymmetric masking (2602.14983) appeared only as a reference [snippet, unverified].
- **Unchanged gap.** The earlier note's "no theory for the cross-modal case" still holds after this search.

## 7. Video, audio, 3D and any-to-any: designs that could transfer (Q7)

**Conclusion.** Four designs transfer most directly to image-text. (1) Relevance masks from a text-aligned teacher (STM, Text-Guided Video MAE). (2) Keep-one-per-cluster masks (ClusterSTM). (3) Learned masks by reward (KR-MAE, 3D). (4) Dirichlet budgets over which modalities are input and which are target (4M).

- **Video.** STM (CVPR 2025, 30% text-guided) [snippet]; ClusterSTM (CVPR 2026) [abstract]; MGMAE (2023) as anchor.
- **Audio-visual.** AVF-MAE++ (2025, preprint) uses dual masking across audio and video [snippet]. HSC-MAE (2026, preprint) finds that retrieval peaks at low ratios, 0.1 to 0.3, and falls at high ones [snippet]. CAV-MAE (2023) found mask strategy mattered for retrieval, not classification [snippet].
- **3D.** KR-MAE (AAAI) learns where to mask by reward [snippet]. Ross3D and Reg3D rebuild masked views or geometry features from a teacher's latents [snippet].
- **Any-to-any.** 4M samples input and target token budgets per modality from a Dirichlet; difficulty is set mainly by the number of visible inputs [snippet]. 2025 to 2026 any-to-any masked models (Omni-Diffusion, Muddit, the tri-modal model above) report schedules but no ablation of guided masks [snippet, abstract].

**Contradiction, shown.** Retrieval-oriented audio-visual work prefers low ratios (0.1 to 0.3); dense-feature work prefers 75% (SALM); FLIP-style efficiency uses 50 to 75%. Our reading: the best ratio depends on the task read out, so one ratio cannot be called best.

## Evidence table

| Paper | Year | Venue | What is masked | How chosen | Target | Stage | Headline vs baseline | Read |
|---|---|---|---|---|---|---|---|---|
| CLIP-PGS (Pei et al.) | 2025 | CVPR 2025 | image patches (dropped) | edge mask + optimal transport, growing ratio | none (contrastive only) | pre-training, CC12M | +4.6 zero-shot avg over FLIP at 0.5× time | [full] tables |
| SALM (Li et al.) | 2026 | Preprint | DINOv2 patch features | random 75% | DINOv2 features from CLIP context | post-training of CLIP, ImageNet | ADE20K 36.96 → 42.83 mIoU | [full] |
| TC-JEPA (Huang et al.) | 2026 | ICML 2026 | image patch features | I-JEPA blocks | features, caption-conditioned | pre-training | gains over I-JEPA (no numbers) | [abstract] |
| VL-JEPA (Chen et al.) | 2025 | Preprint | none stated | — | text embeddings | VLM training | better with 50% fewer trainable params | [abstract] |
| LaVer (Li et al.) | 2025 | Preprint | vision tokens in LLM | not stated | LLM latents | MLLM training | dense-task gains (no numbers) | [abstract] |
| ROSS | 2025 | ICLR 2025 | input image | — | pixels or VAE latents, denoised | instruction tuning | fine-grained and hallucination gains | [snippet] |
| ProMIM (Bui et al.) | 2025 | ACM MM 2025 workshop | image patches | "simple" strategy | masked image features | prompt learning | over CoOp/CoCoOp (no numbers) | [abstract] |
| R²MAE (Dong et al.) | 2025 | NeurIPS 2025 | patches, tokens | random ratio per sample | input | pre-training (unimodal; transfer flagged) | beats best fixed ratio | [abstract] |
| TIACBM | 2025 | Findings ACL 2025 | text tokens | decaying, cyclic ratio | tokens | pre-training (text; transfer flagged) | beats easy-to-hard | [snippet] |
| ClusterSTM (Zhuang et al.) | 2026 | CVPR 2026 | video tokens | keep one per cluster by temporal density | relevance reconstruction | pre-training | SOTA among efficient models | [abstract] |
| STM (Wu et al.) | 2025 | CVPR 2025 | video tokens | text-guided, 30% | — | pre-training | 30% best | [snippet] |
| Kumbhar et al. | 2026 | CVPR 2026 | answer tokens | hybrid linear + deterministic schedule | tokens | dVLM fine-tuning | up to +6.1 step success rate | [abstract] |
| CD-APC (Hu et al.) | 2026 | Preprint | answer tokens at decoding | visual-evidence gates | — | inference | gains on 5 benchmarks (no numbers) | [abstract] |
| Bethune et al. | 2026 | Preprint | text, image, audio tokens | schedules studied | tokens | pre-training | findings not in abstract | [abstract] |
| Compressed-CLIP masking | 2026 | NeurIPS 2026 (unverified) | background at test time | segmentation | — | inference | +82.5% to −100% relative worst-group | [snippet] |
| JEPA paradox (Dinh, Vo) | 2026 | Preprint | text spans | — | latents | analysis | text-side collapse, 5 seeds | [abstract] |
| DeepMIM | 2025 | WACV 2025 | patches | random | CLIP features vs pixels | pre-training (unimodal) | 83.8 vs 82.6 top-1 | [snippet] |

## Anchors for phase 2 (classic 2021 to 2024)

- MAE (He et al., CVPR 2022): random 75% patch masking, pixel target.
- BEiT (ICLR 2022) and BEiT v2 (2022): tokenizer targets; v2 with a CLIP-distilled codebook.
- MaskFeat (CVPR 2022), MILAN (2022), EVA (CVPR 2023), MaskDistill / "A Unified View of MIM" (2022): feature targets, CLIP teachers.
- SimMIM (CVPR 2022), data2vec (ICML 2022), I-JEPA (CVPR 2023): latent targets.
- AttMask (ECCV 2022), ADIOS (ICML 2022), SemMAE (NeurIPS 2022), Hard Patches Mining (CVPR 2023), MGMAE (ICCV 2023): guided and learned masks.
- FLIP (CVPR 2023), A-CLIP (ICCV 2023), CLIPA and CLIPA-v2 (2023), cluster masking (CVPR 2024), Centered Masking (2024): masking in CLIP pre-training.
- MaskCLIP (CVPR 2023), SLIP (ECCV 2022), SILC (2023), Weers et al. (CVPR 2023), CFM-ViT (ICCV 2023): masked or self-supervised losses beside contrastive ones.
- M3AE (2022), MaskVLM (ICLR 2023), VL-BEiT (2022), FLAVA (CVPR 2022), MAMO (SIGIR 2023), Verma et al. (2022), Bitton et al. (Findings EMNLP 2021), KD-VLP (2021): joint image-text masking and text masking ratios.
- Text-Guided Video MAE (ECCV 2024), VideoMAE (NeurIPS 2022), CAV-MAE (ICLR 2023), CrossMAE (CVPR 2024): video and audio-visual mask design.
- 4M (NeurIPS 2023), 4M-21 (2024), UniDisc (2025): any-to-any masking.
- Wettig et al. (EACL 2023), Kong et al. (CVPR 2023), CLIP-KD (CVPR 2024): ratio analysis and masked distillation.

## Search record

37 web searches on 2026-12-02 (extended mode for most), plus 20 page fetches (3 refused arXiv API calls; 17 arxiv.org abstract or HTML pages). Query words by number:
(1) text-guided image patch masking contrastive language-image pre-training 2025; (2) masked fine-tuning CLIP image token masking robustness fine-grained alignment 2025; (3) vision-language JEPA latent prediction masked image text 2025 2026; (4) semantic-aware masking efficient CLIP pre-training token dropping beyond random FLIP 2025; (5) masked distillation CLIP teacher feature prediction student 2025 2026; (6) masking ratio curriculum schedule multimodal pre-training easy-to-hard; (7) visual token masking during instruction tuning MLLM hallucination 2025; (8) masked modelling compositionality vision-language contrastive 2025 hard negatives; (9) diffusion vision-language model November 2026 masked discrete; (10) vision-language diffusion training mask schedule complementary masking 2026; (11) learned adversarial masking image-text mask generator 2025; (12) video-text pre-training masking strategy 2025 motion- or text-guided; (13) audio-visual MAE masking strategy 2025 cross-modal ratio; (14) any-to-any masked multimodal 2025 4M follow-up Dirichlet token budget; (15) theoretical analysis masked multimodal cross-modal reconstruction contrastive provable 2025; (16) CLIP dense features masked image modelling self-distillation 2025 open-vocabulary segmentation; (17) "Text-Conditional JEPA"; (18) "When Masking Helps or Hurts Robustness in Compressed CLIP"; (19) caption token masking CLIP fine-tuning long captions MLM text encoder 2025; (20) reconstructive visual instruction tuning follow-ups masked visual token latent target; (21) unmasking order remasking multimodal diffusion visual grounding 2026; (22) diffusion MLLM training masking visual and text tokens late 2026; (23) patch dropout token dropping CLIP efficiency small data harm; (24) masked image consistency CLIP few-shot prompt tuning test-time 2025; (25) object-aware semantic masking VLP 2025 noun phrases regions; (26) masked image modelling target comparison pixel CLIP tokenizer 2025; (27) modality dropout whole-modality masking vision-language 2025; (28) image versus text masking asymmetry language prior 2025; (29) 3D point cloud language masked pre-training mask strategy 2025; (30) masked reconstruction auxiliary loss fine-tuning pretrained CLIP COCO Flickr 2025 2026; (31) masked prediction uncertainty calibration VLM diversity 2025; (32) masked feature distillation small CLIP student 2026; (33) language-guided masking visual pre-training CVPR 2026 ICLR 2026; (34) unified discrete diffusion multimodal mask schedule Muddit Lumina-DiMOO; (35) why masking works language-image pre-training theory 2026; (36) complementary masked views image-text contrastive 2025; (37) diffusion VLM late November 2026 masking visual tokens.

**Not done within the budget.** The arXiv API check (refused; 15 ids checked on abs pages instead). Full texts of R²MAE (the ratio theory), TC-JEPA (masking ablation), VL-JEPA, LaVer, ROSS, the tri-modal schedule study and SALM's retrieval appendix. A direct listing of cs.CV and cs.CL submissions from 2026-11-23 to 2026-12-02 (only search engines were used, so newer masked-diffusion papers may be missed). The venues of STM, the compressed-CLIP paper and Muddit. Lumina-DiMOO's schedule. Phase 2's classic anchors.

## Sources

Mask choice and efficiency
- Pei, Chen, Wang, Cai et al. (2025). Seeing What Matters: Empowering CLIP with Patch Generation-to-Selection. CVPR 2025. https://arxiv.org/abs/2503.17080 [full: setup and main tables]
- Zhuang, Huang, Meng, Li et al. (2026). Cluster-Wise Spatio-Temporal Masking for Efficient Video-Language Pretraining. CVPR 2026. https://arxiv.org/abs/2603.22953 [abstract]
- Wu et al. (2025). Video Language Model Pretraining with Spatio-temporal Masking. CVPR 2025 (venue from the CVF page in a search result). https://openaccess.thecvf.com/content/CVPR2025/papers/Wu_Video_Language_Model_Pretraining_with_Spatio-temporal_Masking_CVPR_2025_paper.pdf [snippet]
- Fan et al. (2024). Text-Guided Video Masked Autoencoder. ECCV 2024. https://arxiv.org/abs/2408.00759 [snippet; id unchecked]
- Dong, Wang, Kluger (2025). Understanding and Enhancing Mask-Based Pretraining towards Universal Representations (R²MAE). NeurIPS 2025. https://arxiv.org/abs/2509.21650 [abstract]
- Task-Informed Anti-Curriculum by Masking (2025). Findings of ACL 2025. https://arxiv.org/abs/2502.12953 [snippet; id unchecked; authors not checked]
- Jarcă et al. (2024). CBM: Curriculum by Masking. Preprint. https://arxiv.org/abs/2407.05193 [snippet]
- Xie, Kong, Zheng, Yao et al. (2025). SmartCLIP: Modular Vision-language Alignment with Identification Guarantees. CVPR 2025. https://arxiv.org/abs/2507.22264 [abstract]
- Lavoie et al. (2026). CLIP Is Shortsighted: Paying Attention Beyond the First Sentence (DeBias-CLIP). CVPR 2026. https://arxiv.org/abs/2602.22419 [snippet; cited only for its related-work claims on Fix-CLIP and SmartCLIP]
- Li, Fan, Hu, Feichtenhofer, He (2023). Scaling Language-Image Pre-training via Masking (FLIP). CVPR 2023. https://arxiv.org/abs/2212.00794 [snippet]
- When Masking Helps or Hurts Robustness in Compressed CLIP: A Pre-Deployment Diagnostic (2026). NeurIPS 2026 (unverified). https://arxiv.org/abs/2609.39704 [snippet; id unchecked; authors not checked]

Targets and post-training
- Li, Dang, Wu, Qiu, Xiao, Wu (2026). Unlocking Fine-Grained Perception in CLIP via Structurally-Aware Latent Masked Modeling (SALM). Preprint. https://arxiv.org/abs/2610.07689 [full: main text to about 77%]
- Huang, Li, Thilak, Littwin, Susskind (2026). Text-Conditional JEPA for Learning Semantically Rich Visual Representations. ICML 2026. https://arxiv.org/abs/2605.03245 [abstract]
- Chen, Shukor, Moutakanni, Chung et al. (2025). VL-JEPA: Joint Embedding Predictive Architecture for Vision-language. Preprint (a search result suggests ICLR 2026: unverified). https://arxiv.org/abs/2512.10942 [abstract]
- Li, Zhang, Peng, Luo et al. (2025). Unleashing the Intrinsic Visual Representation Capability of Multimodal Large Language Models (LaVer). Preprint. https://arxiv.org/abs/2512.06281 [abstract]
- Wang et al. (2024). Reconstructive Visual Instruction Tuning (ROSS). ICLR 2025. https://arxiv.org/abs/2410.09575 [snippet]
- Ross3D (2025), https://arxiv.org/abs/2504.01901; Reg3D (2025), https://arxiv.org/abs/2509.03635. Preprints. [snippet; ids unchecked]
- Bui, Nguyen, Choo (2025). Accelerating Conditional Prompt Learning via Masked Image Modeling for Vision-Language Models (ProMIM). ACM MM 2025 LAVA workshop. https://arxiv.org/abs/2508.04942 [abstract]
- Dinh, Vo (2026). The JEPA Paradox in Language: The Geometry of Linguistic Alternatives. Preprint. https://arxiv.org/abs/2607.23531 [abstract]
- Ren et al. (2025). DeepMIM: Deep Supervision for Masked Image Modeling. WACV 2025. https://openaccess.thecvf.com/content/WACV2025/papers/Ren_DeepMIM_Deep_Supervision_for_Masked_Image_Modeling_WACV_2025_paper.pdf [snippet]
- Masked Channel Modeling Enables Vision Transformers to Learn Better Semantics (2025). Entropy 27(8):794. https://doi.org/10.3390/e27080794 [snippet]
- MaskedCLIP: Bridging the Masked and CLIP Space for Semi-Supervised Medical Vision-Language Pre-training (2025). Preprint. https://arxiv.org/abs/2507.17239 [snippet; id unchecked]
- CLIP-SDMG (2025). Knowledge-Based Systems. https://www.sciencedirect.com/science/article/pii/S0950705125012353 [snippet]
- Yang et al. (2024). CLIP-KD: An Empirical Study of CLIP Model Distillation. CVPR 2024. https://arxiv.org/abs/2307.12732 [snippet]
- NeoMME (2026). Preprint. https://arxiv.org/abs/2609.01657 [snippet; id unchecked]

Masked diffusion vision-language models
- Hu, Zhao, Zhao, Yuan et al. (2026). Look Before You Commit: Visual-Evidence-Guided Decoding for Multimodal Diffusion Language Models (CD-APC). Preprint. https://arxiv.org/abs/2611.31677 [abstract]
- Liu, Huang, Sun, Liu (2026). Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model. Preprint. https://arxiv.org/abs/2611.15238 [abstract]
- Kumbhar, Liao, Appalaraju, Singh (2026). Towards GUI Agents: Vision-Language Diffusion Models for GUI Grounding. CVPR 2026. https://arxiv.org/abs/2603.26211 [abstract]
- Hong, Yoon, Hwang (2026). Mitigating Mask Prior Drift and Positional Attention Collapse in Large Diffusion Vision-Language Models. Preprint. https://arxiv.org/abs/2605.14530 [abstract]
- Bethune et al. (2026). Tri-modal masked diffusion pretrained from scratch (title not recorded). Preprint. https://arxiv.org/abs/2602.21472 [abstract]
- Attention-Aware Remasking (2026). Findings of EMNLP 2026. https://aclanthology.org/2026.findings-emnlp.765/ [snippet]
- Thinking Diffusion (2026), https://arxiv.org/abs/2604.05497; ST-Veto (2026), https://arxiv.org/abs/2607.17884; Where-to-Unmask (2026), https://arxiv.org/abs/2602.09501. Preprints. [snippet; ids unchecked]
- Omni-Diffusion (2026), https://arxiv.org/abs/2603.06577; Muddit (2025; ICLR 2026 per a search result, unverified), https://arxiv.org/abs/2505.23606; Coupled Manifold Discrete Absorbing Diffusion (2026), https://arxiv.org/abs/2601.04056. [snippet; ids unchecked]
- LaViDa (Li et al. 2025), complementary masking. NeurIPS 2025 (per the proceedings URL in a search result). https://arxiv.org/abs/2505.16839 [snippet for this detail]

Other modalities, theory, uncertainty
- AVF-MAE++ (2025), https://arxiv.org/abs/2509.24214; HSC-MAE (2026), https://arxiv.org/abs/2604.04229. Preprints. [snippet]
- KR-MAE (reinforced masking for point clouds). AAAI (year not checked). https://ojs.aaai.org/index.php/AAAI/article/view/37471 [snippet]
- Mizrahi et al. (2023). 4M. NeurIPS 2023. https://arxiv.org/abs/2312.06647 [snippet]
- Dufumier et al. (2025). What to Align in Multimodal Contrastive Learning? (CoMM). ICLR 2025. https://openreview.net/pdf?id=Pe3AxLq6Wf [snippet; authors not checked]
- Uncertainty-Guided Dropout Decoding (2025). NeurIPS 2025 (per a search result). [snippet; link not recorded]
- Are vision language models robust to uncertain inputs? (2025). Preprint. https://arxiv.org/abs/2505.11804 [snippet]
