# Multimodal masking from 2021 to 2026: designed masks and feature targets win mainly in pre-training from scratch, and masked fine-tuning of a pretrained CLIP is reported only for person and video retrieval

Date: 2026-12-02 (Amsterdam). Research-loop step 3, phase 2 of the multimodal masking search. Depth: deep. Budget used: 34 of 40 web searches and 18 of 20 page fetches (17 returned content, 1 HTTP 403). Marks: **[full]** main text or main tables read; **[abstract]**; **[snippet]** search snippet only; **[meta]** existence, title and venue checked, content not read. "Our reading:" marks opinion. Two terms are new here. A *guided mask* is a mask chosen by a rule from the image or text content, not uniformly at random. *Token dropping* is masking that removes patches only to save compute, with nothing predicted at the masked places. This note extends `2026-12-02_multimodal_masking_newest.md` (phase 1; its papers are cited by name only), `2026-11-23_masking_by_design.md` and `2026-10-03_lever_review.md`. Numbers taken from those notes carry a pointer.

**arXiv ids.** We did not try the arXiv API, since it refused every call in phase 1. We checked these ids through their arxiv.org/abs page or the ar5iv mirror (title matched): 2109.02040, 2112.04482, 2205.14204, 2208.02131, 2208.12262, 2209.01540, 2210.10615, 2212.00794, 2301.06958, 2301.07836, 2303.12501, 2305.07910, 2309.00775, 2405.08815, 2504.13181. All other ids are **unchecked**.

## Summary

1. **Fine-tuning a pretrained CLIP with a masked loss (Q3): done, but not for general image-text retrieval.** Since 2023 it has been reported for text-to-person retrieval and for video-text retrieval.
   - IRRA adds random 15% text masking to CLIP fine-tuning and lifts CUHK-PEDES Rank-1 from 68.19 to 71.23.
   - MASCOT adds attention-guided video masks: MSR-VTT text-to-video R@1 goes from 46.6 to 48.3, and random masks fall below no masking.
   - For COCO or Flickr30K, we found none in 2021 to 2024. The first image-text case we found is MACCO (ACL 2026), which reports a small retrieval drop [snippet].
2. **Mask choice (Q1).** In almost every classic comparison a guided mask was at least as good as a random one, by about 0.5 to 4 points. Random masks often did not beat no mask at all. Phase 1's CLIP-PGS confirms this. The one exception: an attention-guided mask lost in VIOLETv2 (CVPR 2023).
3. **The FLIP contradiction (Q2) has two parts.** First, FLIP's gain at LAION-400M scale comes from the larger batch that masking makes possible. At an equal batch of 16k, 50% masking scored 68.5 against 68.6 unmasked. Second, the loss at CC12M scale was first reported by Wei et al. (CVPR 2024). CLIP-PGS's baseline rows repeat Wei et al.'s numbers to the decimal, so they are not an independent reproduction.
4. **Targets (Q4).** Four multimodal papers compare targets inside one recipe: VIOLETv2, CFM-ViT, MaskCLIP and MAMO.
   - In contrastive image-text recipes, feature targets beat pixels (CFM-ViT: 30.7 against 27.1 LVIS rare-class AP).
   - VIOLETv2 found that the target ranking does not carry over from video-text to image-text data. On image-text data only pixel targets did not hurt.
   - No paper compares pixel, tokenizer-code, teacher-feature and other-modality targets together on image-text data.
5. **Ratios (Q5).** Joint masking used image ratios of 50 to 75% and text ratios of 20 to 75%. A 15% text ratio was too low in every vision-language test. Inside a wide band the ratio curves are flat. Text masking used as token dropping hurt CLIP (FLIP: −2.2 points).
6. **Null and negative results (Q6) are common.**
   - Beside a contrastive loss at scale: Weers et al.; FLIP's reconstruction loss.
   - In fusion-encoder pre-training: ViLT, METER, and VIOLETv2 on image-text data.
   - In distillation: CLIP-KD; MaskDistill at 300 epochs.
   - As plain masked language and image modelling in a dual encoder: ConLIP.
   - The gains cluster in three settings: small data, dense tasks, and designs that condition the masked prediction on the global embedding or the other modality.
7. **Corrections to earlier notes.**
   - MaskCLIP's zero-shot Flickr30K gain over CLIP is +17.2 / +12.8 R@1, not +8.7 / +8.0.
   - ADIOS was published at ICML 2022.
   - SILC uses self-distillation with no masking.
   - The "+1.2 over CLIP" for FLIP in phase 1 matches none of FLIP's tables.

## 1. Mask choice: what is masked and how the mask is chosen

**Conclusion.** Between 2021 and 2024, guided masks matched or beat random masks in nearly every test, and random masks often did not beat no mask. Learned and adversarial masks stayed in unimodal self-supervised learning. Image-text work used attention, clusters, the image centre, or syntax.

**Unimodal founders.**
- **AttMask** (ECCV 2022): a teacher's attention picks the hidden patches; it beats random masking on ImageNet k-NN at most ratios, and the margin narrows at 70% [snippet].
- **ADIOS** (ICML 2022): learns an occlusion network adversarially. Semantic masks, ground-truth ones best, gave the best features; tested on ImageNet-100 scale only [snippet].
- **SemMAE** (NeurIPS 2022): semantic parts with an easy-to-hard schedule [snippet].
- **Hard Patches Mining** (CVPR 2023): predicts the per-patch loss and masks the hardest patches. In the journal extension it reached 84.2% (ViT-B, 800 epochs), +0.6 over MAE at 1,600 epochs [snippet].
- **A counter-result** (2206.04846): masking high-attention patches as augmentation lowered accuracy (75.24 against a 76.31 baseline), while masking low-attention patches raised it (77.87) [snippet].

**Video.** VideoMAE (NeurIPS 2022) tube masking at 90% beat random masking at 90% by 1.3 points on Something-Something v2 (69.6 against 68.3) and 0.5 on Kinetics-400 [snippet]. VIOLETv2 (Fu et al., CVPR 2023) found the opposite for an attended mask. The attended mask scored 54.7 average recall against 57.6 for random and cost about four times the training time. Random plus blockwise masks scored best at 58.3 [full: tables].

**CLIP pre-training.**
- **A-CLIP** (ICCV 2023) keeps the text-relevant half of the tokens, scored by an EMA teacher. On YFCC15M, a random 50% view scored 35.0 against 37.6 for CLIP, and the attention view 39.5 (lever review, section 3.4).
- **Centered masking** (Liang and Larson 2024, preprint) samples masks from a Gaussian centred on the image. It claims gains over FLIP on smaller data; no numbers were read [snippet].
- **CLIPA** (NeurIPS 2023): on the text side, syntax masking lost the least when text was cut to 4 tokens: a 3.0-point drop, against more than 4.0 for truncation, random and block masking (B/16) [snippet].
- **Cluster masking** (Wei, Pan, Owens, CVPR 2024) masks clusters of similar patches; see Table 1.

**Table 1. Cluster masking against FLIP and CLIP (CC12M, ViT-B/16; Wei et al. 2024) [full: main tables].**

| Method | ImageNet zero-shot (%) | COCO R@1, the paper's first retrieval column |
|---|---|---|
| CLIP | 36.1 | 34.60 |
| FLIP (random 50%) | 34.4 | 32.62 |
| Cluster, embedding similarity | 36.3 | 34.26 |
| Cluster, RGB similarity, min. ratio 30% | 36.6 | 35.87 |

- At a matched minimum ratio of 50%, cluster masking beat FLIP by 1.6 points (36.0 against 34.4).
- The fetched text labelled the first column "text to image". Phase 1 read the same number as image-to-text. The direction is not settled.

**Guided masks while fine-tuning a pretrained CLIP.**
- **MASCOT** (2023): attention-guided masks during CLIP fine-tuning for video retrieval (section 6).
- **Xiao et al.** (CVPR 2023): masks objects or context from class-activation maps while fine-tuning CLIP for classification; object masks gave the best robustness [snippet].
- **VFE-TPS** (arXiv 2024): uses text-guided masked image modelling on CLIP for person retrieval (lever review, section 3.1).

**Later work.** CLIP-PGS (CVPR 2025) confirms guided over random at equal time; ClusterSTM and STM carry this to video (phase 1). VIOLETv2's negative result for attended masks was not retested.

Our reading: guided masks win when they are cheap and remove redundant patches. They can lose when they make training slower or the task too hard.

## 2. What the masked part must predict

**Conclusion.** Classic work showed that semantic feature targets beat pixels and tokenizer codes for image transfer, and that the teacher's quality matters more than its type. Four multimodal papers compare targets in one recipe. Three favour features. VIOLETv2 shows that the ranking changes with the data type.

**Unimodal lineage.** Table 2 gives the targets in one comparison table, MaskDistill's (Peng et al., TMLR 2023).

**Table 2. Targets for ViT-B masked image modelling (MaskDistill's Table 2) [full: tables].**

| Method | Target | Epochs | ImageNet fine-tune top-1 (%) | ADE20K mIoU |
|---|---|---|---|---|
| MAE | pixels | 1,600 | 83.6 | 48.1 |
| MaskFeat | HOG | 1,600 | 84.0 | — |
| BEiT | DALL-E codes | 800 | 83.2 | 45.6 |
| BEiT v2 | CLIP-distilled codes | 1,600 | 85.5 | 53.1 |
| data2vec | EMA features | 800 | 84.2 | — |
| MVP | CLIP-B features | 300 | 84.4 | 52.4 |
| MaskDistill | CLIP-B features | 800 | 85.5 | 54.3 |

In MaskDistill's teacher ablation (300 epochs), the teacher's data mattered more than its type. A CLIP teacher trained on CC3M gave 83.7%, the 400M-pair CLIP gave 85.0%, and DINO gave 84.5% [full].
- **EVA** (CVPR 2023) regresses CLIP features and scales well; EVA weights stabilise giant CLIP training [snippet].
- **UTA** (2024; TMLR per its arXiv page, an ICLR 2025 poster page also lists it, unverified) aligns unmasked tokens with a frozen CLIP. A ViT-L reached 78.5% zero-shot ImageNet with no contrastive loss [snippet].

**Target comparisons in multimodal recipes.**
- **VIOLETv2** (CVPR 2023; video-language, WebVid, 15% random masking) compared eight targets. On DiDeMo average recall: none 51.8, pixels 52.6, HOG 49.8, depth 50.2, flow 52.9, DALL-E codes 51.3, Swin image features 57.6, CLIP features 52.1, video features 55.4. On MSR-VTT R@1, CLIP features were best (30.0 against 26.0 for none). On image-text data (CC3M), pixels stayed level (58.4 against 58.4) and the others fell (image features 54.9) [full: tables].
- **CFM-ViT** (Kim et al., ICCV 2023; contrastive on ALIGN, apparently from scratch, 75% masking): rare-class LVIS AP was 27.4 with no reconstruction, 30.7 with a joint image-text embedding target, 27.1 with pixels and 27.2 with first-layer features. With feature reconstruction and positional-embedding dropout, zero-shot COCO R@1 went from 59.3 / 43.4 to 60.1 / 44.2 [full: ablations].
- **MaskCLIP** (Dong et al., CVPR 2023): pixel prediction beside CLIP (CLIP+MAE) against self-distillation of EMA features (Table 3, section 5). Cross-entropy over online codewords beat a squared-error feature loss: 44.5 against 43.8 zero-shot [full: tables].
- **MAMO** (SIGIR 2023): feature targets beat pixels in fine-tuning, COCO 75.8 / 59.1 against 76.6 / 59.2 (lever review, section 3.1).
- **Other-modality targets.** RILS (CVPR 2023) predicts, for each masked patch, a probability distribution over sentence embeddings. MVP (2022) uses CLIP image features as BEiT's target [abstract; snippet].

**Later work.** DeepMIM (WACV 2025) confirms CLIP features over pixels for unimodal models. SALM, TC-JEPA, VL-JEPA and LaVer moved to latent targets (phase 1). No later paper retested VIOLETv2's finding that the best target differs between video-text and image-text data.

**Contradiction, shown.** In VIOLETv2, CLIP-feature targets were near the no-target baseline on DiDeMo but best on MSR-VTT R@1. So the best target changed between two benchmarks of one paper.

## 3. Ratio and schedule per modality (Q5)

**Conclusion.** Joint image-text masking used 50 to 75% of the image and 20 to 75% of the text. A 15% text ratio was too low wherever vision-language work tested it. Inside a wide band, results barely moved. No classic image-text paper scheduled both ratios over training.

**Table 3. Ratios per modality in classic work.**

| Paper (venue) | Setting | Image ratio | Text ratio | Finding | Read |
|---|---|---|---|---|---|
| Bitton et al. (Findings EMNLP 2021) | LXMERT | — | 15% against one object word | at 15%, 36% of captions get no mask and 45 to 50% of masked tokens are stop words; object-word masking +0.15 to +4.03 points, largest at 10% of the data | [full: main results] |
| Wettig et al. (EACL 2023) | text only | — | 15 to 80% | 40% beats 15%; 80% keeps 95% of fine-tuning performance | [abstract] (2026-11-23 note) |
| Verma et al. (2022, preprint) | fusion VLP | — | 15 to 60% | +3.00 / +4.11 COCO R@1 at 60% against 15% | lever review |
| M3AE (2022, preprint) | CC12M, no contrastive loss | 75% | 75% | text 50 to 90% helps; best at 75% | [full] |
| MaskVLM (ICLR 2023) | 4M pairs | 60% | 30% | text 0.15 to 0.30: Flickr30K fine-tuned R@1 80.30 / 92.50 to 81.26 / 94.10; image 0.5 to 0.7 within 0.56 R@1 | [full: ablations] |
| MaskCLIP (CVPR 2023) | YFCC15M | 75% | 20%, loss weight 0.05 | weight 1 drops zero-shot to 36.5 | [full] |
| Weers et al. (CVPR 2023) | 11.3M and 1.4B | 75% | 75% | loss weights 0.1 and 0.05 | [full] |
| FLIP (CVPR 2023) | LAION-400M | 50% best | dropping 50% | random text dropping −2.2, prioritised −0.4 | [full] |
| ConLIP (Findings EMNLP 2022) | 5.3M and 9.5M pairs | 50% | 15% | — | [full] |
| IRRA (CVPR 2023) | CLIP fine-tune | 0% | 15% | — | [full] |
| VIOLETv2 (CVPR 2023) | video | 15 to 75% | — | 30% best (58.2 against 57.3 to 57.6) | [full] |
| VideoMAE (NeurIPS 2022) | video | 90 to 95% | — | tubes at 90% best | [snippet] |
| MASCOT (2023) | CLIP fine-tune, video | 70% and 50% (two masks) | — | — | [full] |
| MaskDistill (TMLR 2023) | ImageNet | 40% blockwise | — | blockwise better at low ratios | [full] |

**Schedules.** 4M (NeurIPS 2023) draws per-modality token budgets from a Dirichlet distribution, which gives each sample its own ratio. A higher α (the Dirichlet parameter) transferred better to RGB tasks. A lower input α transferred better to new input modalities [snippet]. SemMAE used an easy-to-hard schedule. Kong et al. (CVPR 2023) tie the ratio to which latent level is learned (2026-11-23 note).

**Later work** confirms the high text ratio: Liang and Larson (WACV 2026) explain it with word frequency, and NeoMME (2026) finds that images help most at 90% text masking (phase 1). R²MAE's per-sample random ratio (NeurIPS 2025) generalises 4M's per-sample budgets. CLIP-PGS's growing ratio adds a schedule. Audio-visual retrieval preferred low ratios, 0.1 to 0.3 (HSC-MAE, phase 1). That differs from the 50 to 75% used in image-text work.

## 4. Joint image-text masking

**Conclusion.** Masking alone, with no contrastive loss, learns transferable features but trails contrastive models. Its value shows as an addition. It works best when one modality is masked per pass and the prediction can read the whole other modality or its global embedding.

- **FLAVA** (CVPR 2022): the macro average rose from 70.06 for contrastive only to 74.23 with masked multimodal modelling plus image-text matching, and 75.85 for full FLAVA. The ablation adds the two together, so the masked part cannot be separated. Image masks are blockwise with dVAE-code targets; text 15% [full: Table 3].
- **M3AE** (2022, preprint): no contrastive loss. ImageNet linear probe 61.3 against 44.6 for MAE; CLIP's 69.0 is not from a matched run [full].
- **MaskVLM** (Kwon et al., ICLR 2023): starts from ImageNet ViT and RoBERTa, not CLIP. Flickr30K fine-tuned R@1 (image / text retrieval): ITC+ITM 79.96 / 92.30; adding the masked language loss 80.34 / 92.00; adding the masked image loss 80.12 / 91.50; both 81.26 / 94.10. Masking alone gave 76.08 / 90.30. Masking one modality per pass beat masking both (COCO R@1 60.1 / 76.3 against 59.5 / 76.0) [full].
- **VL-BEiT** (2022) and **BEiT-3** (2022): masked data modelling with tokenizer targets as the main objective [snippet]. **EVE** (2023): masked signal modelling only, reported as 3.5 times faster than contrastive plus matching pre-training [snippet]. **MAMO** (SIGIR 2023): joint masking with latent targets from a self-distillation teacher [snippet].
- **Frank et al.** (EMNLP 2021) showed the asymmetry: masked-text prediction depends on the image, but masked-region prediction barely depends on the text (2026-11-23 note).
- **ConLIP** (Luo et al., Findings EMNLP 2022): dual encoder from ImageNet-21k ViT-B/16 and BERT. The masked heads read only the other modality's pooled [CLS] vector plus masked tokens. With plain masked heads, the heads ignored the pooled vector: attention to it was 0.06 for plain heads, against 0.17 for conditioned ones [full].

**Table 4. ConLIP at 5.3M pairs (R@1; COCO 5k and Flickr30K 1k) [full: Table 1].**

| Model | COCO fine-tuned T2I / I2T | Flickr fine-tuned T2I / I2T | COCO zero-shot T2I / I2T |
|---|---|---|---|
| Contrastive only | 46.8 / 62.7 | 70.7 / 86.9 | 27.0 / 39.8 |
| + plain masked image and text heads | 46.3 / 62.3 | 70.8 / 86.4 | 27.0 / 39.4 |
| + heads conditioned on the pooled vector | 47.5 / 63.4 | 71.8 / 87.2 | 28.0 / 40.3 |

Masking: image 50%, text 15%, pixel L1 target for the image (SimMIM-style). The gains are below one point and come from single runs.

**Later work** keeps the "reconstruct from the other modality" design: MACCO (ACL 2026), TC-JEPA (ICML 2026) and LaVer (phase 1).

## 5. Masking beside a contrastive loss

**Conclusion.** On 11 to 15M pairs, adding masked prediction to CLIP helped by 4 to 7 ImageNet zero-shot points. At 1.4B pairs a pixel-target version hurt. Token dropping (FLIP) gains through the larger batch it allows, not through masking itself. Feature targets and designed masks recover gains at scale.

**Table 5. Masked objectives beside CLIP (ImageNet zero-shot %, zero-shot R@1) [full: tables].**

| Paper, data | Model | ImageNet | Flickr I2T / T2I | COCO I2T / T2I |
|---|---|---|---|---|
| MaskCLIP, YFCC15M, 25 epochs | CLIP | 37.6 | 52.9 / 32.8 | 27.5 / 17.7 |
| | CLIP + MAE (pixels) | 42.1 | 57.3 / 41.1 | — |
| | SLIP | 42.8 | 58.6 / 41.3 | 33.4 / 21.5 |
| | MaskCLIP | 44.5 | 70.1 / 45.6 | 41.4 / 25.5 |
| | MaskCLIP without its text loss | 42.8 | 65.0 / 41.6 | — |
| Weers et al., 11.3M | CLIP / MAE-CLIP | 29.7 / 33.8 | — | — |
| Weers et al., 1.4B, average pooling | CLIP / MAE-CLIP | 61.8 / 57.4 | 78.8 / 77.3, 62.3 / 62.0 | 51.9 / 53.0, 36.6 / 37.0 |
| Weers et al., 1.4B, max pooling | CLIP / MAE-CLIP | 63.7 / 60.9 | 80.5 / 81.2, 65.3 / 64.2 | 55.3 / 54.4, 39.0 / 37.7 |

**FLIP** (Li et al., CVPR 2023; ViT-L/16, LAION-400M, 6.4 epochs) [full]:
- Unmasked at a 16k batch: 68.6. At 50% masking, 69.6 with a 32k batch, but 68.5 at 16k. At 75% masking, 68.2 with a 64k batch.
- Adding an MAE reconstruction loss changed 69.6 to 69.4 at 50% and 68.2 to 67.9 at 75%.
- A short unmasked tuning added +0.5 and +1.3.
- At full scale: FLIP L/14 scored 74.6 against 73.1 for the authors' CLIP. Zero-shot COCO R@1 was 60.2 / 44.2 against 59.1 / 43.2.

**Others.**
- **DeCLIP** (2022) adds a masked language loss to the text tower as within-modality self-supervision [snippet; venue not checked].
- **LightCLIP** (2023, preprint) adds a masked language loss that fuses unmasked image embeddings [snippet].
- **SILC** (ECCV 2024) is local-to-global self-distillation with no masking. It does not belong among the masked anchors listed in phase 1 [snippet].
- **CFM-ViT** and **cluster masking** are covered in sections 1 and 2.

**Contradictions, shown.**
1. Weers et al. found no benefit at 1.4B pairs. Perception Encoder (2025, preprint) reports that a MaskFeat-style regulariser lifts COCO zero-shot retrieval by 3.8 to 4.1 R@1 at scale [snippet; its abstract does not mention masking]. SigLIP 2, TIPS and TIPSv2 also adopt masked feature terms (phase 1). Our reading: Weers et al. used pixel targets; the later adopters use feature targets, which agrees with CFM-ViT's pixel against feature result.
2. FLIP gained over CLIP at LAION-400M; Wei et al. (2024) found FLIP below CLIP at CC12M (Table 1). CLIP-PGS (2025) repeats Wei et al.'s CLIP, FLIP and embedding-cluster numbers to the decimal (36.1, 34.4, 36.3 ImageNet; 34.6, 32.6, 34.3 COCO). So it is not an independent check, and phase 1's "E-CLIP" is probably Wei et al.'s embedding variant (inferred from the numbers). Our reading: FLIP never showed a gain at equal batch, so the two results need not conflict. Whether Wei et al. enlarged FLIP's batch was not checked.

## 6. Masking in fine-tuning, adaptation and distillation (Q3)

**Conclusion.** A pretrained CLIP has been fine-tuned with masked losses and scored on retrieval since 2023, but only for person retrieval and video retrieval. For classification, masked adaptation of CLIP is also documented. For general image-text retrieval on COCO or Flickr30K we found no 2021 to 2024 case. In distillation, masking rarely adds to plain feature matching.

**Table 6. Pretrained CLIP adapted with masking.**

| Paper (venue) | Start | Masked part, mask choice | Target | Readout | Result | Read |
|---|---|---|---|---|---|---|
| IRRA (CVPR 2023) | CLIP ViT-B/16 | text 15% random; image unmasked | tokens, from full image | CUHK-PEDES Rank-1 | 68.19 → 71.23 (masked head alone), 73.38 full | [full: ablation] |
| BiLMa (ICCV 2023 workshops) | IRRA | adds masked image modelling | — | Rank-1 | −0.52 | lever review |
| VFE-TPS (arXiv 2024; KBS 2025) | CLIP | text-guided image masks | pixels | person retrieval | helped as the only auxiliary | lever review |
| MASCOT (2023; ACM MM per one listing, unverified) | CLIP ViT-B/32 | video tubes by attention, 70% and 50% | contrastive, features | MSR-VTT T2V R@1 | 46.6 → 48.3; random 45.8 (50%), 46.2 (70%) | [full: tables] |
| MUST (ICLR 2023) | CLIP ViT-B/16 | image patches | masked image modelling plus self-training | ImageNet, no labels | 68.3 → 77.7 | [snippet] |
| Xiao et al. (CVPR 2023) | CLIP ViT-B/32 | object or context masks from class-activation maps | pretrained model's features | out-of-distribution accuracy | better trade-off; object masks best | [snippet] |
| CLIPA-v2 (2023, preprint) | its own H/14, fine-tuning stage | random, block, grid | none (token dropping) | ImageNet zero-shot | 25%: 78.2 / 78.0 / 77.9; 75%: 76.2 / 74.3 / 76.2 | [snippet] |

**General image-text retrieval.**
- **Not CLIP initialisations:** ConLIP and MaskVLM start from ImageNet ViTs and BERT or RoBERTa.
- **Trained from scratch:** MaskCLIP, FLIP, A-CLIP, cluster masking, Weers et al. and CFM-ViT.
- **Pre-training:** LightCLIP is a pre-training method.
- **Test-time:** test-time training with MAE (NeurIPS 2022) is unimodal [snippet].

Phase 1 found SALM (retrieval only in an unread appendix) and MACCO (ACL 2026). Per a snippet, MACCO's masked fine-tune of CLIP costs 0.4% retrieval and 1.5% zero-shot accuracy against the original CLIP. That corrects phase 1's statement that no 2025 to 2026 masked fine-tune reports retrieval.

**Distillation.**
- **CLIP-KD** (CVPR 2024): masked feature distillation performed the same as plain feature distillation [snippet].
- **MaskDistill**: no mask scored 85.3 against 85.0 at 40% after 300 epochs, and 85.2 against 85.5 after 800 epochs [full].
- **UMT** (ICCV 2023) distils a frozen CLIP into a video student. It masks low-semantic tokens and aligns only the unmasked ones [snippet].
- **FD-CLIP** (Wei et al., ICCV 2023) improves CLIP fine-tuning by feature distillation, with no masking [snippet].

## 7. Video, audio, 3D and any-to-any (short)

- **Video-language:**
  - VideoMAE (90% tubes), VIOLETv2 (targets, ratios, masks) and MASCOT are covered above.
  - MILES (2022) uses a snapshot video encoder as an evolving tokenizer for masked video targets [snippet].
  - MAC (2022, preprint) reports that "blindly applying the masked-then-prediction" scheme is negative for retrieval, and uses masked contrastive learning instead [snippet].
  - Text-Guided Video MAE (ECCV 2024) is covered in phase 1.
- **Audio-visual:** CAV-MAE (ICLR 2023): contrastive and masked losses complement each other. The mask strategy mattered for retrieval, not classification; uniform unstructured masking was worst for retrieval [snippet].
- **Any-to-any:** 4M (NeurIPS 2023): Dirichlet budgets (section 3); difficulty is set mainly by the number of visible input tokens [snippet]. 4M-21 (2024) as in the earlier notes.
- **3D:** no classic anchor read; phase 1 covers the 2025 work.

## 8. Masked discrete diffusion (pointer)

The training schedule of masked diffusion draws a new mask ratio for each sample, which is the 4M and R²MAE idea in generative form. The 2026-11-23 note covers the models, the theory and Masked Diffusion Captioning's comparison of a tuned fixed ratio with the diffusion schedule. Phase 1 covers the 2026 decoding-side papers.

## 9. Did masking ever hurt?

**Conclusion.** Yes, often. The reported harms fall into five groups:
- pixel or tokenizer targets beside a contrastive loss at scale;
- random masks against no mask;
- text masking used as token dropping;
- masked image modelling in fusion-encoder pre-training;
- masking added to distillation.

**Table 7. Null and negative results, 2021 to 2024.**

| Paper | Setting | What did not help or hurt | Size | Read |
|---|---|---|---|---|
| ViLT (2021), reported by METER | fusion pre-training | masked patch regression | no gain | [snippet] |
| METER (CVPR 2022) | fusion pre-training | masked image modelling | −3.96 to −6.28 Flickr image-retrieval R@1 | lever review |
| VIOLETv2 (CVPR 2023) | image-text CC3M | every target except pixels | e.g. image features 54.9 against 58.4 | [full] |
| VIOLETv2 | video | attended mask; HOG, depth targets | −2.9; −2.0 and −1.6 average recall | [full] |
| FLIP (CVPR 2023) | CLIP pre-training | MAE loss; text dropping; 75% image mask | −0.2 / −0.3; −2.2; 68.2 against 68.6 | [full] |
| Weers et al. (CVPR 2023) | CLIP, 1.4B pairs | MAE with CLIP | −4.4 / −2.8 ImageNet zero-shot | [full] |
| MaskCLIP (CVPR 2023) | CLIP, YFCC15M | text loss at weight 1 | 36.5, below CLIP's 37.6 | [full] |
| ConLIP (Findings EMNLP 2022) | dual encoder | plain masked image and text heads | −0.5 / −0.4 COCO R@1 | [full] |
| MaskVLM (ICLR 2023) | fusion pre-training | masked image loss alone | +0.16 / −0.80 Flickr fine-tuned R@1 | [full] |
| A-CLIP (ICCV 2023) | CLIP | random 50% view | 35.0 against 37.6 | lever review |
| Wei et al. (CVPR 2024) | CLIP, CC12M | FLIP random 50% | −1.7 ImageNet | [full] |
| MASCOT (2023) | CLIP fine-tune, video | random masks | −0.8 / −0.4 R@1 | [full] |
| CFM-ViT (ICCV 2023) | contrastive | pixel target | 27.1 against 27.4 rare-class AP | [full] |
| CLIP-KD (CVPR 2024) | distillation | masked feature distillation | no gain | [snippet] |
| MaskDistill (TMLR 2023) | distillation | 40% mask at 300 epochs | −0.3 top-1 | [full] |
| Bitton et al. (2021) | fusion pre-training | stop-word masking | below 15% random | [full] |
| CAV-MAE (ICLR 2023) | audio-visual | uniform masking | worst retrieval | [snippet] |
| BiLMa (2023) | CLIP fine-tune, person | masked image loss on IRRA | −0.52 Rank-1 | lever review |

Our reading: positive cases share at least one of three features. The masked prediction is conditioned on the global embedding or on the other modality (ConLIP, IRRA, MaskVLM), the target is a semantic feature (CFM-ViT, MaskCLIP), or the data are small. Nearly all comparisons above are single runs.

## Timeline

| Year | Paper | Venue | Design line | What it established | Read |
|---|---|---|---|---|---|
| 2021 | Bitton et al. | Findings EMNLP 2021 | text ratio, word choice | 15% random wastes captions; object words help most at low data | [full] |
| 2021 | Frank et al. | EMNLP 2021 | joint masking | text depends on image, not the reverse | earlier note |
| 2022 | MAE; BEiT; MaskFeat; SimMIM | CVPR 2022; ICLR 2022; CVPR 2022; CVPR 2022 | targets, ratio | 75% random pixels; codes; HOG | [meta, not re-checked] |
| 2022 | FLAVA | CVPR 2022 | joint masking | masked multimodal plus matching adds 4.2 macro points | [full] |
| 2022 | DeCLIP | not checked | beside contrastive | text masked language loss in CLIP | [snippet] |
| 2022 | AttMask | ECCV 2022 | mask choice | attention-guided beats random | [snippet] |
| 2022 | ADIOS | ICML 2022 | learned mask | adversarial occluder; semantic masks best | [snippet] |
| 2022 | VideoMAE | NeurIPS 2022 | ratio, mask choice | 90% tubes | [snippet] |
| 2022 | M3AE | Preprint | joint ratios | 75% text with 75% image | [full] |
| 2022 | ConLIP | Findings EMNLP 2022 | conditioned heads | plain heads null; pooled-vector heads +0.7 | [full] |
| 2022 | MaskDistill, MVP | TMLR 2023; preprint | targets | CLIP-feature targets; teacher data matter | [full]; [snippet] |
| 2023 | MaskVLM | ICLR 2023 | joint masking, ratios | 30% text, one modality per pass | [full] |
| 2023 | FLIP | CVPR 2023 | token dropping | gain via batch size; MAE loss null | [full] |
| 2023 | MaskCLIP | CVPR 2023 | beside contrastive, targets | +6.9 ImageNet, +17.2 Flickr R@1 at 15M | [full] |
| 2023 | Weers et al. | CVPR 2023 | beside contrastive | helps at 11.3M, hurts at 1.4B | [full] |
| 2023 | VIOLETv2 | CVPR 2023 | targets, masks | target ranking depends on data | [full] |
| 2023 | IRRA | CVPR 2023 | CLIP fine-tune | masked text head +3.04 Rank-1 | [full] |
| 2023 | MUST; Xiao et al. | ICLR 2023; CVPR 2023 | CLIP adaptation | masked adaptation for classification | [snippet] |
| 2023 | A-CLIP | ICCV 2023 | mask choice | attention view beats random and CLIP | lever review |
| 2023 | CFM-ViT | ICCV 2023 | targets | joint-embedding target beats pixels | [full] |
| 2023 | UMT | ICCV 2023 | distillation | CLIP teacher, semantic masking | [snippet] |
| 2023 | MASCOT | ACM MM 2023 (unverified) | CLIP fine-tune, video | guided +1.7 R@1; random below none | [full] |
| 2023 | CLIPA | NeurIPS 2023 | text dropping | syntax masking best at short lengths | [snippet] |
| 2023 | 4M | NeurIPS 2023 | any-to-any budgets | Dirichlet per-sample budgets | [snippet] |
| 2023 | Wettig et al. | EACL 2023 | text ratio | 40% beats 15% | [abstract] |
| 2024 | Cluster masking | CVPR 2024 | mask choice | beats FLIP; FLIP below CLIP at CC12M | [full] |
| 2024 | CLIP-KD | CVPR 2024 | distillation | masking adds nothing | [snippet] |
| 2024 | Centered masking | Preprint | mask choice | centre-biased masks | [snippet] |

## Search record

34 web searches on 2026-12-02 (standard mode for most, extended for numbers 7, 20, 28 and 29), 18 page fetches. Query words:
1. ConLIP title, Findings EMNLP 2022
2. fine-tuning pretrained CLIP with masked language modelling auxiliary loss image-text retrieval 2023 implicit relation reasoning
3. "Masked Images Are Counterfactual Samples for Robust Fine-tuning" CLIP
4. IRRA implicit relation reasoning ablation Rank-1 CUHK-PEDES
5. empirical study of CLIP for text-based person search masked language modelling
6. video-text retrieval fine-tuning CLIP masked visual modelling MSR-VTT 2022 2023
7. fine-tune CLIP on COCO Flickr30K with masked image modelling auxiliary loss retrieval 2024
8. Fu et al. video-language masked visual modelling eight targets
9. CLIPA text token reduction strategies
10. Masked Unsupervised Self-training CLIP ICLR 2023
11. RILS language semantic space; MVP CLIP target
12. ViLT masked patch prediction; METER masked image modelling ablation
13. Unmasked Teacher CLIP teacher masking
14. SILC; CFM-ViT
15. AttMask, SemMAE, ADIOS, Hard Patches Mining against random
16. Unified View of Masked Image Modeling targets
17. FLAVA, VL-BEiT, BEiT-3 masking design
18. masked signal modelling without contrastive loss: EVE, VLMAE, MAMO
19. centered masking Gaussian CLIP 2024
20. pretrained CLIP fine-tuning with image-conditioned masked language head, compositional 2023 2024
21. test-time training masked autoencoder CLIP 2023 2024
22. VideoMAE tube masking; CAV-MAE; MGMAE
23. DeCLIP masked language modelling; EVA CLIP-feature target
24. CLIP-KD masked feature distillation
25. CAV-MAE masking strategy; MGMAE
26. Bitton et al. alternative masking strategies
27. "Unmasked Token Alignment"
28. dual encoder from CLIP fine-tuned on COCO with masked language or image loss
29. attention-guided token masking CLIP fine-tuning COCO Flickr30K 2023 2024
30. ADIOS, Hard Patches Mining, MGMAE results
31. masked image modelling as a regulariser when fine-tuning CLIP, 2023 2024
32. 4M ablation of Dirichlet token budgets
33. "Mask to reconstruct" MASCOT venue
34. Hard Patches Mining; MGMAE numbers

**Not done within the budget:**
- MGMAE's numbers.
- The ablations of EVE, VL-BEiT and BEiT-3.
- Full texts of Verma et al., Wettig et al., DeCLIP, UMT, MAC and centered masking.
- 4M's budget tables.
- The person-retrieval line beyond IRRA (RaSa, APTM; not CLIP-based) and TBPS-CLIP's loss study.
- MACCO's retrieval table (snippet only) and Perception Encoder's masked-regulariser ablation (snippet only).
- Whether Wei et al. enlarged FLIP's batch.
- The arXiv API (not tried).

## Sources

Fine-tuning and adaptation of pretrained CLIP
- Jiang, Ye (2023). Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval (IRRA). CVPR 2023. https://arxiv.org/abs/2303.12501 [full: method and ablation]
- Fang, Yang, Zang, Ban, Sun (2023). Mask to reconstruct: Cooperative Semantics Completion for Video-text Retrieval (MASCOT). ACM MM 2023 per one listing (unverified). https://arxiv.org/abs/2305.07910 [full: tables]
- Li, Savarese, Hoi (2023). Masked Unsupervised Self-training for Label-free Image Classification (MUST). ICLR 2023. https://arxiv.org/abs/2206.02967 [snippet]
- Xiao, Tang, Wei, Liu, Lin (2023). Masked Images Are Counterfactual Samples for Robust Fine-tuning. CVPR 2023. https://arxiv.org/abs/2303.03052 [snippet]
- Fujii, Tarashima (2023). BiLMa. ICCV 2023 Workshops. https://arxiv.org/abs/2309.04675 [lever review]
- Shen et al. (2024). Enhancing Visual Representation for Text-based Person Searching (VFE-TPS). Knowledge-Based Systems 2025. https://arxiv.org/abs/2412.20646 [lever review; snippet]
- Gandelsman, Sun, Chen, Efros (2022). Test-Time Training with Masked Autoencoders. NeurIPS 2022. https://arxiv.org/abs/2209.07522 [snippet]
- Wei et al. (2023). Improving CLIP Fine-tuning Performance. ICCV 2023. https://openaccess.thecvf.com/content/ICCV2023/papers/Wei_Improving_CLIP_Fine-tuning_Performance_ICCV_2023_paper.pdf [snippet]
- Li, W. et al. (2026). MACCO. ACL 2026. https://aclanthology.org/2026.acl-long.1490.pdf [snippet for the retrieval figures]

Masking beside a contrastive loss, and token dropping
- Li, Fan, Hu, Feichtenhofer, He (2023). Scaling Language-Image Pre-training via Masking (FLIP). CVPR 2023. https://arxiv.org/abs/2212.00794 [full: Tables 1, 2, 5]
- Weers, Shankar, Katharopoulos, Yang, Gunter (2023). Masked Autoencoding Does Not Help Natural Language Supervision at Scale. CVPR 2023. https://arxiv.org/abs/2301.07836 [full: main tables]
- Dong et al. (2023). MaskCLIP: Masked Self-Distillation Advances Contrastive Language-Image Pretraining. CVPR 2023. https://arxiv.org/abs/2208.12262 [full: tables]
- Kim, Angelova, Kuo (2023). Contrastive Feature Masking Open-Vocabulary Vision Transformer (CFM-ViT). ICCV 2023. https://arxiv.org/abs/2309.00775 [full: ablations]
- Wei, Pan, Owens (2024). Efficient Vision-Language Pre-training by Cluster Masking. CVPR 2024. https://arxiv.org/abs/2405.08815 [full: main tables]
- Yang et al. (2023). Attentive Mask CLIP (A-CLIP). ICCV 2023. https://arxiv.org/abs/2212.08653 [lever review]
- Li, Wang, Xie (2023). An Inverse Scaling Law for CLIP Training (CLIPA). NeurIPS 2023. https://arxiv.org/abs/2305.07017 [snippet]; CLIPA-v2 (2023). Preprint. https://arxiv.org/abs/2306.15658 [snippet]
- Liang, Larson (2024). Centered Masking for Language-Image Pre-Training. Preprint. https://arxiv.org/abs/2403.15837 [snippet]
- Li, Y. et al. (2022). Supervision Exists Everywhere (DeCLIP). Venue not checked. https://arxiv.org/abs/2110.05208 [snippet]
- LightCLIP (2023). Preprint. https://arxiv.org/abs/2312.00674 [snippet]
- Naeem et al. (2023). SILC. ECCV 2024. https://arxiv.org/abs/2310.13355 [snippet]
- Bolya, Huang, Sun et al. (2025). Perception Encoder. Preprint. https://arxiv.org/abs/2504.13181 [abstract; masked-regulariser claim from a snippet]

Joint image-text masking and ratios
- Luo, Xi, Zhang, Li, Zhao, Ma (2022). Conditioned Masked Language and Image Modeling for Image-Text Dense Retrieval (ConLIP). Findings of EMNLP 2022, 130–140. https://aclanthology.org/2022.findings-emnlp.10 [full]
- Kwon et al. (2023). Masked Vision and Language Modeling for Multi-modal Representation Learning (MaskVLM). ICLR 2023. https://arxiv.org/abs/2208.02131 [full: ablations]
- Geng et al. (2022). Multimodal Masked Autoencoders Learn Transferable Representations (M3AE). Preprint. https://arxiv.org/abs/2205.14204 [full]
- Singh et al. (2022). FLAVA. CVPR 2022. https://arxiv.org/abs/2112.04482 [full: Table 3]
- Bao et al. (2022). VL-BEiT. Preprint. https://arxiv.org/abs/2206.01127 [snippet]
- Zhao et al. (2023). MAMO. SIGIR 2023. https://arxiv.org/abs/2210.04183 [snippet; lever review]
- EVE (2023). Masked signal modelling only. Venue not checked. https://arxiv.org/abs/2308.11971 [snippet]
- Bitton, Stanovsky, Elhadad, Schwartz (2021). Data Efficient Masked Language Modeling for Vision and Language. Findings of EMNLP 2021. https://arxiv.org/abs/2109.02040 [full: main results]
- Verma et al. (2022). Uniform Masking Prevails in Vision-Language Pretraining. Preprint. https://arxiv.org/abs/2212.05195 [lever review]
- Wettig, Gao, Zhong, Chen (2023). Should You Mask 15% in Masked Language Modeling? EACL 2023. https://arxiv.org/abs/2202.08005 [abstract, earlier note]
- Dou et al. (2022). METER. CVPR 2022. https://arxiv.org/abs/2111.02387 [snippet; lever review]

Targets
- Peng, Dong, Bao, Ye, Wei (2022). A Unified View of Masked Image Modeling (MaskDistill). TMLR 2023 (per an mlanthology listing). https://arxiv.org/abs/2210.10615 [full: tables]
- Fu et al. (2023). An Empirical Study of End-to-End Video-Language Transformers with Masked Visual Modeling (VIOLETv2). CVPR 2023. https://arxiv.org/abs/2209.01540 [full: tables]
- Yang et al. (2023). RILS: Masked Visual Reconstruction in Language Semantic Space. CVPR 2023. https://arxiv.org/abs/2301.06958 [abstract]
- Wei et al. (2022). MVP: Multimodality-guided Visual Pre-training. Venue unverified. https://arxiv.org/abs/2203.05175 [snippet]
- Fang et al. (2023). EVA. CVPR 2023. https://arxiv.org/abs/2211.07636 [snippet]
- Liu, Zheng, Liu, Liu, Li (2024). Enhancing Vision-Language Model with Unmasked Token Alignment (UTA). TMLR per arXiv (an ICLR 2025 poster page also lists it; unverified). https://arxiv.org/abs/2405.19009 [snippet]
- Yang et al. (2024). CLIP-KD. CVPR 2024. https://arxiv.org/abs/2307.12732 [snippet]
- Li, K. et al. (2023). Unmasked Teacher (UMT). ICCV 2023. https://arxiv.org/abs/2303.16058 [snippet]

Guided masks (unimodal founders)
- Kakogeorgiou et al. (2022). AttMask. ECCV 2022. https://arxiv.org/abs/2203.12719 [snippet]
- Shi, Siddharth, Torr, Kosiorek (2022). Adversarial Masking for Self-Supervised Learning (ADIOS). ICML 2022, PMLR 162. https://proceedings.mlr.press/v162/shi22d.html [snippet]
- Li et al. (2022). SemMAE. NeurIPS 2022. https://arxiv.org/abs/2206.10207 [snippet]
- Wang et al. (2023). Hard Patches Mining for Masked Image Modeling. CVPR 2023. https://arxiv.org/abs/2304.05919 [snippet; numbers from the journal extension 2312.13714]
- Masked Autoencoders are Robust Data Augmentors (2022). Preprint. https://arxiv.org/abs/2206.04846 [snippet]
- He et al. (2022). MAE. CVPR 2022; Bao et al. (2022). BEiT. ICLR 2022; Wei et al. (2022). MaskFeat. CVPR 2022; Xie et al. (2022). SimMIM. CVPR 2022; Baevski et al. (2022). data2vec. ICML 2022; Assran et al. (2023). I-JEPA. CVPR 2023 [meta, from phase 1's anchor list, not re-checked]

Video, audio, any-to-any
- Tong et al. (2022). VideoMAE. NeurIPS 2022. https://arxiv.org/abs/2203.12602 [snippet]
- Gong et al. (2023). Contrastive Audio-Visual Masked Autoencoder (CAV-MAE). ICLR 2023. https://arxiv.org/abs/2210.07839 [snippet]
- Mizrahi et al. (2023). 4M. NeurIPS 2023. https://arxiv.org/abs/2312.06647 [snippet]
- MILES (2022). https://arxiv.org/abs/2204.12408; MAC: Masked Contrastive Pre-Training for Efficient Video-Text Retrieval (2022). https://arxiv.org/abs/2212.00986. Preprints [snippet]
