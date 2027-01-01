# Research record: adversarial attacks, defences and explanations in ocular recognition

Last updated: 30 Dec 2026 (Swin-B robustness and explanations 29–30 Dec: section 4.27; Swin-B pair trained 28 Dec: sections 2 phase 9, 3, 4.26; extra checks added 28 Dec: sections 2 phase 8, 3, 4.23–4.25; UBIPr added 27–28 Dec: sections 2 phase 7, 3, 4.19–4.22; phase 2 added 25 Dec: phase 6, 4.12–4.18). Phase 1 text below is unchanged except where marked. Base paper: Krishnamurthy & Rattani, *ABRobOcular: Adversarial Benchmarking and Robustness Analysis of Datasets and Tools for Ocular-Based User Recognition* (preprint, SSRN 5123794; code `github.com/Bharath-K3/ABRobOcular`, commit 7d117b7). Dataset: Kaggle copy of VISOB (`mubashirulhassan00/visob-augmented-recent`, 134,258 images). BTP evaluation (phase 1): 10–11 Dec 2026. Phase 2 (supervisor's asks after the evaluation): a robust ViT, newer explanation methods (DeepLIFT, Shapley Flow), segmentation with SAM; added: a robust CNN.

**Where we stand (25 Dec, phase 2).** Five models are compared under the same cross-session protocol: a 2 × 2 of **robust / normal × CNN (ResNet-50) / ViT (ViT-S)**, plus phase 1's `attn`. (1) **Robustness comes from robust ImageNet pre-training, not from the architecture:** the robust ResNet and the robust ViT are fooled by PGD on 14 % and 17 % of images at 1/255 (100 images each, no gradient masking), both normal models on 100 %; robust pre-training costs 3–4 points of clean accuracy. (2) **Attacks made on robust models transfer; attacks made on normal models do not** (8/255: 34–78 % vs ≤ 24 %), and almost nothing from outside gets into a robust model. (3) **Phase 1's explanation findings hold on all five models:** defences restore labels but not explanations; failed attacks on the robust models leave the part attributions unchanged. (4) **Three levels of one explanation:** ASA (which parts), Shapley Flow (how the parts' evidence reaches the score; it sums exactly to ASA; the ViTs route 80–86 % of it through the class token), DeepLIFT (pixel detail; exact on the ResNets, 60–90 % off on the ViTs, most faithful after ASA on the robust models). (5) **The eye masks hold on blind labels** drawn from scratch (iris IoU 0.87, sclera 0.68; phase 1's prefilled labels had overstated sclera by 0.20); SAM 2.1 does not improve them and text-prompted SAM 3 fails on eye anatomy. Negative results: an explanation-based attack warning is no better than the model's own margin; adversarial training (phase 1) was not repeated. Open: a second seed, part-restricted attacks (UBIPr: done 27 Dec, below).

**UBIPr, a second dataset (27 Dec).** The four phase 2 models were retrained on UBIPr (Canon EOS 5D DSLR, visible light, 4–8 m; 254 persons, only 88 of them with a second session) with the VISOB recipe, and explained with UBIPr's own segmentation masks registered onto our crops. **What replicates:** the robust models resist PGD with no gradient-masking flag, while both normal models fall at 1/255; attacks made on robust models transfer (72–90 % at 8/255) and attacks made on normal models do not reach the robust ones (≤ 10 %); **defences restore labels, not explanations, on all four models**; ASA is the most faithful explanation; DeepLIFT is exact on the ResNets and not on the ViTs; the ViTs route 76–90 % of the evidence through the class token, and failed attacks on the robust ViT lower that route while its region routes stay put. **What differs:** UBIPr is much harder across sessions (test accuracy 45–68 %, against 88–98 % on held-back session-1 images); robust pre-training costs 11–15 points there (3–4 on VISOB) and leaves the robust models easier to attack (PGD 1/255: 51 % and 46 %, VISOB 14 % and 17 %); failed attacks on the robust models move the part shares slightly (about −0.06 to −0.09, CIs excluding zero) where on VISOB they did not; after ASA the CAMs, not DeepLIFT, are the most faithful on the robust models. The UBIPr explanation results rest on 35 images of 13 persons per model: directional (CIs), not significant after Holm (section 4.22). With the pairing of Alonso-Fernandez et al. 2025 (one frontal image per eye, session and distance) the best model reaches 11.6 % EER on the 44 held-out persons, short of the published UBIPr results on that pairing (1.31 % for their fused CNNs): the UBIPr models are a replication testbed, not a state-of-the-art UBIPr system (section 4.20).

**Extra checks (27–28 Dec).** **AutoAttack confirms the PGD robustness numbers** at 1 and 2 of 255 (robust ResNet 15 % vs PGD 14 % at 1/255, robust ViT 17 % vs 17 %) and finds 5–11 points more at 4/255; Square, which uses no gradients, breaks no image that APGD missed. **Attacks restricted to one eye part show the iris and sclera are weak spots beyond their size:** an attack on the iris fools the robust ResNet 27 points [+16, +39] more often at 8/255 than the same area moved elsewhere, the normal ResNet 47 points more at 2/255; the lid is less vulnerable than the same area elsewhere. Both hold when only controls that fell on skin are kept. **ASA's part results survive a 3-pixel error in every mask border.** On UBIPr, attack success does not differ by gender and recognition is better for women on all four models (13 women: descriptive); skin tone cannot be measured on VISOB's phone images (sections 4.23–4.25).

**Swin-B pair (28–30 Dec).** A third architecture, a windowed hierarchical transformer: the robust Swin-B (RobustBench `Liu2023Comprehensive_Swin-B`) and the normal one (timm, ImageNet-1k) trained with the same recipe. Robust pre-training again costs clean accuracy (test 90.6 % vs 95.8 %; unseen-subject EER 5.47 % vs 4.26 %; section 4.26). **The robust Swin is robust, with no gradient masking:** PGD fools it on 13 / 46 / 86 % of images at 1 / 2 / 4 of 255, the same as the robust ResNet (14 / 44 / 86 %). **The other findings repeat on Swin:** attacks made on it transfer to every other model (47–75 % at 8/255) while attacks made on the normal Swin reach no robust model; defences restore labels, not explanations; ASA is the most faithful explanation (section 4.27). The Swin extra checks (part attacks, mask stability, AutoAttack) are still to run.

**Phase 1 summary (3 Dec).** On the base paper's model, everything is run: the corrected attacks (C1) reach 100 % success with PGD, BIM and CW at 1/255; attacks move explanations off the iris even when they fail to flip the label (C2, with validated masks); JPEG and bit-depth defences fall to adaptive attacks at every budget, and a restored label does not bring back the explanation (C3). For the extension asked for by the supervisor: validated eye masks (done), two attention models under a leak-free cross-session protocol (done), the base paper's head and plain pooling under the same protocol (done: the base paper's head has twice the open-set error of any pooling head; learned attention is best, and mask supervision costs part of its gain), part-level Shapley explanations under attack (done: the most faithful attribution in every model; attacks turn iris and sclera against the true identity; the mask-supervised attention map looks anatomical but does not reflect what drives the decision). On the defence side (3 Dec): adversarial fine-tuning of the attention model gave no robust model within our compute (section 4.10); an explanation-consistency detector built on ASA (explain the input and its JPEG copy, flag disagreement) is the best of six detectors on the attention model at 5 % false alarms, 19–39 points above Feature Squeezing, but not on the base paper's head, and, like every detector tested, it fails against attacks built through the squeezer (section 4.11).

---

## 1. Research question and contributions

**Question.** When an ocular recognition model (Xception + ArcFace, as in the base paper) is attacked, which eye parts does its evidence move away from and towards, do defences restore that evidence and not only the label, and does guiding the model's attention to the eye anatomy change this?

| # | Contribution | Status (3 Dec) | Evidence |
| --- | --- | --- | --- |
| C1 | Corrected re-benchmark of the base paper's white-box attacks | **Holds** | 300-image ablation, 25 Oct (section 4.2) |
| C2 | Explanation shift under attack, with validated masks and controls | **Holds, per condition**: attacks move maps more than noise in 42 of 42 groups, including failed attacks; successful attacks take iris mass from the true-class map | Notebook 4, 1 Dec (section 4.3) |
| C3 | Do defences restore explanations | **Holds, reframed**: label restoration does not restore the explanation; both defences fall to adaptive attacks at every budget | Notebook 4, 1 Dec (sections 4.3, 4.4) |
| C4 | Training-free attack detection from explanation consistency | **Revived 3 Dec, narrower**: with exact part attributions (ASA) and JPEG, the best detector on the attention model at 5 % false alarms (PGD 1/255: 74 % vs Feature Squeezing 55 %; difference +19 points, 95 % CI +12 to +27); AUROC still ties prediction-only detection at 1/255, as on 31 Oct; worse than Feature Squeezing on the base paper's head at 1/255; no detector survives attacks built through the squeezers | Pilot and notebook 7, 3 Dec (section 4.11) |
| D1 | Adversarially fine-tuned (robust) attention model | **Not achieved** | Top layers only: no robustness; all layers: training collapsed; section 4.10 |
| E1 | Validated anatomical eye masks for VISOB | **Done** | 60 hand labels, section 4.7 |
| E2 | Anatomy-guided attention (mask-supervised attention, masks needed only in training) | **Done** (1 seed): pooling heads halve the base paper's open-set EER at 1/6.5 of its size; learned attention is best; mask supervision costs part of that gain | Section 4.8 |
| E3 | Anatomical Shapley Attribution (ASA): exact Shapley values over eye-part groups, under attack and defence, with matched noise controls | **Done**: most faithful attribution in every model; shows attacks turn the eye parts against the true identity; shows the mask-supervised attention is plausible but not faithful | Notebook 3, 2 Dec (section 4.9) |
| P1 | Robust ViT and robust CNN (2 × 2: robust / normal × ResNet-50 / ViT-S), same recipe as phase 1 | **Done**: robustness follows robust pre-training, not the architecture; no gradient masking | Phase 2 notebooks 1–2, 16–24 Dec (sections 4.12, 4.13) |
| P2 | Transfer attacks across the five models | **Done**: robust sources transfer, normal sources do not; robust targets are hard to reach | 5 × 5 matrix, 24 Dec (section 4.14) |
| P3 | Explanations of the robust models under attack and defence (ASA, DeepLIFT, Shapley Flow) | **Done**: phase 1's findings hold on all five models; three-level explanation; DeepLIFT exact on CNNs | p2c and p2r runs, 22–24 Dec (sections 4.15, 4.16) |
| P4 | Eye masks on blind labels; SAM 2.1 and SAM 3 | **Done**: masks validated without prefill; SAM gives no gain | 36 blind labels, 23 Dec (section 4.17) |
| P5 | Explanation-based warning of failed attacks on the robust ViT | **Negative**: no better than the margin | Script 30, 23 Dec (section 4.18) |
| P6 | Second dataset: UBIPr (four phase 2 models trained on it; robustness, transfer, explanations with UBIPr's own masks) | **Done; explanations directional**: robustness, transfer and "defences restore labels, not explanations" replicate; UBIPr is harder across sessions and robust pre-training costs more there; ASA on 35 images / 13 persons | UBIPr notebooks 1–3, 25–27 Dec (sections 4.19–4.22) |
| P7 | AutoAttack on the five VISOB models | **Done**: PGD's numbers hold at 1–2/255; AutoAttack adds 5–11 points at 4/255; Square adds nothing (no sign of masking) | Extra checks 2, 28 Dec (section 4.23) |
| P8 | Part-restricted attacks; mask stability | **Done**: iris and sclera are weak spots beyond their size, the lid is not (also with controls on skin only); ASA stable under ±3 px border errors | Extra checks 1 and 2b, 27–28 Dec (section 4.24) |
| P9 | Fairness | **Partial**: UBIPr gender, descriptive (13 women); VISOB skin tone not measurable | Extra checks 1 and UBIPr fairness, 27–28 Dec (section 4.25) |
| P10 | Third architecture: robust and normal Swin-B | **Done except extra checks**: parity passed; test 90.6 % / 95.8 %; robust Swin PGD 1/255 13 %, no masking; 7 × 7 transfer; ASA + DeepLIFT + Flow on 42 images; findings 1–5 repeat | Swin notebooks 1 and 2, 28–30 Dec (sections 4.26, 4.27) |

Related work to position against: AttNet (Zhao & Kumar, TIFS 2018: fixed gain inside the eye region, masks needed at test time), Doh et al. 2024 (KernelSHAP over face regions), Chakraborty et al., CVPR-W 2022 (heatmap shift under attack in face recognition), SAD (arXiv 2020, explanation restoration), Ye et al., IJIS 2021 (explanation-based detection). For the detector (section 4.11): Feature Squeezing (Xu, Evans & Qi, NDSS 2018: prediction change under squeezers), ML-LOO (Yang et al., AAAI 2020: dispersion of feature attributions), Ko et al., AdvML 2021 (unsupervised detection from model explanations), PASA (Bhusal et al., 2024: sensitivity of prediction and attribution to noise), and Carlini & Wagner, AISec 2017 (detectors bypassed by adaptive attacks).

---

## 2. Research log

Dates are commit or run dates. PR numbers refer to `nandininautiyal/ocular-adv-xai`.

### Phase 0: set-up and reproduction (12 Sep – 9 Oct)

- **12 Sep.** Repository created; base paper's components vendored with attribution (`third_party/`).
- **24–30 Sep.** Recognition model (Xception + ArcFace) and a Phase 0 smoke test on a small HuggingFace subset (PR #1, #2).
- **3 Oct.** Reference `create_model` wrapped; manifest builder for the Kaggle VISOB copy; paper-style 60/20/20 split with a symlink tree; training script; training moved to legacy Keras 2, the reference code's target (PR #3, #4).
- **8 Oct.** **Baseline trained** (`notebooks/baseline-run.ipynb`): 300 classes, 10 epochs, batch 32, learning rate 1e-4, 173 min on a T4; test accuracy 97.94 % (margin-free). Deviation: the paper says 100 epochs; 10 is the shipped reference config and fits one Kaggle session. Checkpoint `Xception_ArcFace_full.keras` shared as Kaggle dataset `ocular-xception-arcface-full-baseline`. Clean-evaluation script added (PR #5–#8). AGENTS.md started.
- **9 Oct.** Clean evaluation: **97.96 % (13,585 of 13,868)**, by device, lighting, eye and phase. Attack smoke test on the baseline with the reference FGSM, BIM, MIM and PGD (100 images, ε = 0.001).

### Phase 1: explanation pipeline (13 Oct – 24 Oct)

- **13 Oct.** White-box attacks rewritten on **margin-free ArcFace logits** (the margin is a training device; attacking or explaining through it is wrong at inference); black-box attacks (patch occlusion, monocle) fixed. Defences split into inference-time (JPEG, bit depth) and training-time (strip, patch). LayerCAM and sign-corrected Eigen-CAM on `block14_sepconv2_act`. Heatmap divergence metrics (Spearman, top-k, JS, cosine, L2, SSIM, centre of mass). Experiment runner with true-class explanations and noise / defended-clean controls (PR #10–#13).
- **14 Oct.** Requirements pinned to the checkpoint's environment; margin-loss option for attacks; attack validation scripts; heatmap demo.
- **20–21 Oct.** Heuristic ocular concept masks (iris circle, sclera, periocular ellipse) and mask QC (PR #14–#16).
- **22–24 Oct.** Heatmap region mass per concept; CI on every PR; **test split pinned** to the training run's 13,868 test images (before this, a new Kaggle session reshuffled the split and inflated accuracy to 98.61 %); detection by explanation consistency (C4) with baselines; statistics and figures; **attack ablation reproducing the vendored attacks** (PR #17–#27).
- **26–27 Oct.** Experiments evaluated on 8-bit inputs; 2/255 kept as exactly two 8-bit levels (PR #29, #30). An earlier full run had run 2/255 as one level: discarded.

### Phase 2: first full runs (25 – 27 Oct)

- **25 Oct** (Kaggle, commit 34b4db9): 600 test images at 1/255 and 2/255; full 8-bit detection run (300 calibration + 300 evaluation images); **attack ablation on 300 images** (one per subject, float budgets, no CW).
- **27 Oct** (Kaggle, `main` da52f8c): **full run**, 600 test images (2 per subject, seed 2), budgets 1, 2 and 4 of 255 in 8 bits, heuristic masks, 110.7 min. Results in section 4.3.

### Phase 3: re-check and change of direction (31 Oct – 2 Nov)

- **31 Oct.** Four audits of code, raw results and every claim. Kept: the attacks, the exact 8-bit budgets, the statistics, 97.96 %. Changed:
    - C2 reframed and C3 to be analysed per condition with a matched control; C4 dropped (section 1).
    - **Data leakage found:** in the random split, 98.2 % of test images share subject, device, lighting, eye and session with training images (consecutive video frames). 97.96 % only reproduces the base paper. New models use a **cross-session protocol** (train on enrollment, test on verification) plus open-set verification (EER, TAR at fixed FAR).
    - **Synthetic frames found** in the Kaggle copy: enrollment folders hold about 1.8 × the official count; frames numbered 1010 and up are synthetic. All new runs use `--max-frame 1009`.
    - Restoration and robustness claims need **adaptive attacks** (BPDA, transform-robust PGD).
- **Late Oct.** Supervisor: C1–C4 not novel enough; asked for novelty in the model, the segmentation masks and the explanation method.
- **1–2 Nov.** Six fix PRs merged (PR #31–#37): runner v2 (exact budgets, quantisation-aware CW with confidence margin, monocle placement), analysis v2 (region shift by outcome, area-baseline null, restoration within conditions), adaptive attacks (`14`), learned eye masks and labelling pack (`17`, `18`), cross-session and open-set verification (`02 --protocol`, `15`), dataset check (`16`), and `notebooks/next_run.ipynb`. Team agreed to hand-label 60 images.
- **2 Nov.** **New direction built** (merged 18 Nov, PR #38): anatomy-guided heads (`gap`, `attn`, `attn_mask`, `parts`, `attnet_gate`), compact training masks (`21`), Anatomical Shapley Attribution (`22`, `23`) with KernelSHAP / LIME baselines and verification pairs, gradient-masking check (`24`), attention-scaled attack `aas_pgd`, UBIPr cross-dataset protocol. Tested on tiny models and synthetic data only.

### Phase 4: hardening (16 – 23 Nov)

- **16–18 Nov.** `15` skips unreadable images; `--max-frame` in `02` and `15`; `03 --resume` refuses changed settings; notebooks leave out synthetic frames; same-eye verification templates in ASA (PR #40).
- **21 Nov.** Notebooks accept TF 2.21 (Kaggle's image) (PR #41). **Cross-session baseline `cs_s1` trained** (best epoch 22, stopped at 27, cap 30).
- **22–23 Nov.** Anatomy notebook: KernelSHAP budget, masking-check schedule, epoch cap 40 (cross-session baseline needed 27 epochs); eye-mask weight download race fixed; ASA on paired models; masking check on the baseline; lid-edge sensitivity check (PR #42, #43).

### Phase 5: Kaggle runs for the extension (30 Nov – )

Runs use two Kaggle accounts (A and B), with notebooks in `notebooks/kaggle/`.

- **30 Nov, notebook 1** (account A, `main` 97ce92b): cross-session split and open-set list built; training masks for all 44,886 split images (60 from hand labels, 44,826 segmented by the periorbital model in 82 min); 1,200-image explanation pool (4 verification images per class); timing run. Results in sections 4.6 and 4.7.
- **30 Nov, notebook 1b** (CPU session): **eye masks validated** against the 60 hand labels. Section 4.7.
- **30 Nov – 1 Dec, notebook 2** (account A, `main` ca7cae0): **`attn_mask` and `attn` trained** (40 epochs each, 380 and 370 min, one per T4) and evaluated. Section 4.8.
- **1 Dec, notebook 2** (account B, `main` ca7cae0): **`baseline` and `gap` trained** under the same recipe (39 and 35 epochs, both stopped early; 350 and 317 min) and evaluated. A first attempt failed after 18 min (an older notebook copy required masks). Section 4.8.
- **1 Dec, notebook 4** (formerly `next_run`, account A, `main` dab100e, 3.5 h): base paper's model with learned masks for all 13,868 test images; experiment v2 on the same 600 images as 25 and 27 Oct (89,382 rows, 165 min); adaptive attacks on 300 of them (86 min); verification P1 and P3; dataset check (72 min); analysis v2. Every step and every hard check passed. Results in sections 4.3–4.5.
- **1–2 Dec, notebook 3** (account A, `main` 3f9c8cb, 7.9 h): gradient-masking check on `attn_mask`, `attn`, `baseline` (100 images each, no flags) and Anatomical Shapley Attribution on 96 common images (51 conditions per image, three hiding methods, KernelSHAP / LIME baselines, verification pairs), then analysis. Section 4.9.
- **2 Dec, notebook 5, run 1** (account B, `main` 968967e, about 3 h): fast adversarial fine-tuning (FGSM with random start, 2/255, margin loss on margin-free logits, 8 epochs) of `attn` and `attn_mask` with the training checkpoints' frozen layers (the first 100 of Xception's 132). PGD accuracy 0 on the validation subset in all 8 epochs for both. Section 4.10.
- **2–3 Dec, notebook 5, run 2** (account B, 4.9 h): every layer trained, `attn` only, two recipes (PGD-3 at 1/255; FGSM at 2/255), Adam 1e-4, 10 epochs. A first attempt stopped at once because the branch held an older copy of `25` (the notebook now writes its own copy). Clean validation accuracy fell to chance (0.2 %) in epoch 1 for both. A third recipe (batch norm frozen, 1e-5, stop after epoch 1 below 30 % clean accuracy) was prepared but not run: adversarial training was dropped (section 5).
- **3 Dec, detector pilot** (CPU, notebook 3's ASA rows): explanation-consistency detection on 96 images; promising on standard attacks (PGD 1/255: 87 % at 5 % false alarms vs 45 % for label change), defeated by BPDA through JPEG. Section 4.11.
- **3 Dec, notebook 7** (account A, scripts `26`, `27` carried in the notebook, about 4 h): detector on 300 images (one per subject) for `attn` and `baseline`; 5 attacks at 1, 2, 4/255; 6 detectors. Analysis rerun on CPU with random tie-breaking (section 5). Section 4.11.

### Phase 6: phase 2, robust models and newer explanations (15 – 25 Dec)

After the evaluation the supervisor asked for: a ViT compared with phase 1 (low attack success? do defences restore explanations there?), newer explanation methods (DeepLIFT, Shapley Flow), and segmentation with SAM / A2LC. A2LC was dropped (it corrects class tags of SAM masks, while our mask errors are boundaries; out of scope for the time). A robust CNN was added so that architecture and robust training can be told apart. Branch `phase2`; phase 2 notebooks in `notebooks/kaggle/phase2-*.ipynb`.

- **16 Dec** (130ae97). Robust ViT-S + ConvStem (RobustBench `Singh2023Revisiting_ViT-S-ConvStem`, adversarially trained on ImageNet at l_inf 4/255) and its normal twin (timm DeiT-S) ported to tf-keras (`src/models/vit.py`), with a weight converter and a parity check against the PyTorch originals (`28`): max logit difference 1.4e-5, same top-1 on every test image. Heads `vit_cls` / `vit_attn`; blocks 0–8 of 12 frozen.
- **16–17 Dec, phase 2 notebook 1.** `p2_robust_vit_cls` and `p2_clean_vit_cls` trained (36 epochs each, best 31, about 340 min) with phase 1's recipe. Section 4.12.
- **17–19 Dec** (417779e, d88d7aa, 8650542). Transfer attacks (`29`); robustness and ASA notebook (notebook 2); DeepLIFT-Rescale next to ASA (`22 --deeplift`, scored by `23`), with Captum's max-pool rule and the attention pool kept in the head block. Runs **p2** (masking check on both ViTs, 3 × 3 transfer matrix, ASA) and **p2b** (+ DeepLIFT, 82 images).
- **22 Dec** (21793a2). **Shapley Flow** (Wang, Wiens & Lundberg, AISTATS 2021) on the graph eye parts → feature-grid regions (+ the ViT class token) → score, computed exactly in closed form and checked against the authors' brute-force code. Run **p2c** (62 images; rvit, cvit, attn): flow credits sum to ASA in every row (max gap 1e-5).
- **23 Dec** (5949897). Explanation-based attack warning (`30`, CPU, on p2c's rows): negative. Section 4.18.
- **23 Dec.** **36 blind hand labels** (one annotator, drawn from scratch, no prefill; 36 subjects, 2 per device × light × eye; from `blind_candidates.csv`, which leaves out the 60 phase 1 images); label QC 0 of 36 flagged. **SAM notebook** (`31`, `phase2-sam-masks.ipynb`): DeepLabV3, SAM 2.1 prompted from it, SAM 3 with text prompts, all scored by `18`. Section 4.17.
- **23–24 Dec** (04bd731). Robust ResNet-50 (RobustBench `Salman2020Do_R50`, l_inf 4/255) and normal ResNet-50 (torchvision IMAGENET1K_V1) ported (`src/models/resnet.py`; parity 6e-6, same top-1), head `rn_gap`, stem and stages 1–3 frozen. **Phase 2 notebook 1:** both trained (39 and 23 epochs, stopped early; 343 and 224 min). Section 4.12.
- **24 Dec, phase 2 notebook 2, run p2r** (04bd731, 2 × T4, about 9 h): masking check on both ResNets, **5 × 5 transfer matrix** (rvit, cvit, attn, rcnn, ccnn; 300 images), ASA + DeepLIFT + Shapley Flow on both ResNets on p2c's probe images (48 of p2c's 62 are correct for all five models). Every row check passed. Sections 4.13–4.16.
- **24–25 Dec.** Supervisor suggested DINOv2 / DINOv3 / Swin; to be decided against UBIPr (section 8). Team handoff plan (Deepanshu) reviewed against the branch.

### Phase 7: UBIPr, a second dataset (25 – 27 Dec)

Branch `ubipr` (from `main` after the phase 2 merge, PR #53). UBIPr (Padole & Proença, ICB 2012; CC BY-NC-SA 4.0) is kept as private Kaggle datasets; crops and masks never leave the Kaggle session (`/tmp`), and the result zips hold numbers only.

- **25 Dec.** UBIPr's Original release (`ubipr.tar`, 10,199 images) uploaded as a private Kaggle dataset ("UBIpr orignal", extracted). Zero-shot notebook (`cross_dataset_ubipr.ipynb`) updated: finds the dataset (tar or folder) and the phase 2 checkpoints by name. 20 on this copy: 10,198 crops, 10,161 usable, 254 persons, 507 eye classes (181 with both sessions).
- **25–26 Dec, UBIPr notebook 1** (zero-shot, all five VISOB models, protocols `ours` and `alonso2025`): ran, but its `results.zip` could not be downloaded from Kaggle; the zero-shot numbers are not recorded yet (section 8).
- **26 Dec, UBIPr notebook 2** (`32`, `phase2-ubipr-training.ipynb`, commit 7183715, 2 × T4, about 3 h): person-level cross-session split; the four phase 2 models trained on UBIPr (`p2u_*`). Only 88 of 254 persons have a second session, which the split had not anticipated (section 4.20).
- **26 Dec.** UBIPr's segmentation release (`ubipr1.tar`, "Single Eyes Segmented") checked on Kaggle with numbers-only cells: 5,509 photographs, 11,018 eye images, each with a grey-scale mask; values 85 iris, 170 sclera, 255 eyebrow, 0 the rest (identified by position and size); no lid or caruncle class; files named after the photograph's odd (left-eye) class with `_L` / `_R`. The eye images are cut from the camera photographs at a higher resolution and with their own framing (not from the released photos), so the masks are registered onto our crops (`33`, section 4.19).
- **27–28 Dec, UBIPr notebook 2 again** (commit 463d12a, 0.47 h, its own output attached: trainings skipped): 15 with the `alonso2025` pairing for the four models, `seen` and `unseen` (section 4.20). A first attempt failed: the robust ResNet's weights could not be downloaded from Google Drive (daily download limit) because the converted weights were not among the inputs; a second ran without a GPU in smoke mode and was stopped.
- **26–27 Dec, UBIPr notebook 3** (`phase2-ubipr-robustness.ipynb`, run `u3`, commit beac5d2, 2 × T4, 6.9 h): masks for the 979 test crops that at least one model classifies correctly; masking check (`24`, about 100 images per model), 4 × 4 transfer matrix (`29`, 90 images), ASA + DeepLIFT + Shapley Flow (`22`, `23`) on 35 images per model (13 persons). Every row check passed in all four reports. Sections 4.21, 4.22.

### Phase 8: extra checks (27 – 28 Dec)

Branch `extra-checks` (from `main` after the UBIPr merge; `main` merged in again on 28 Dec, 92e0023).

- **27 Dec, extra checks 1** (`phase2-extra-checks.ipynb`, run p2x, commit baae615, 2 × T4, 3.65 h): part-restricted attacks (`34`) on all five VISOB models, on p2c's 62 probe images; mask stability (`35`: 22 rerun with each part's border moved ±3 px) on `rcnn` and `rvit`; skin tone (`36`). Sections 4.24, 4.25.
- **28 Dec, UBIPr fairness** (`phase2-ubipr-fairness.ipynb`, run u4, commit 92e0023, 0.5 h): `15 x1` with gender subsets for the four UBIPr models, then `39`. Section 4.25.
- **27–28 Dec, extra checks 2** (`phase2-extra-checks-2.ipynb`, run p2x2, commit 4510c1a, 5.1 h): AutoAttack (`37`) on all five VISOB models (robust ResNet 137 min, robust ViT 213 min, the normal models 10–16 min each). `38` (where the part attacks' controls landed) was skipped because extra checks 1's output was not attached; it now has its own CPU notebook (`phase2-control-composition.ipynb`). Section 4.23.
- **28 Dec, extra checks 2b** (`phase2-control-composition.ipynb`, CPU, commit 92e0023, a few minutes): `38` on extra checks 1's rows: every control rebuilt exactly (area difference 0, overlap difference ≤ 1e-16, 1,250 rows per model), then part vs control split by where the control landed. Section 4.24.
- **28 Dec.** Swin-B pair (RobustBench `Liu2023Comprehensive_Swin-B` and timm `swin_base_patch4_window7_224`) ported to tf-keras with parity checks, configs, tests and three notebooks, on branch `swin` (76d398a). Second-seed notebooks for the four phase 2 models written, not run.

### Phase 9: Swin-B pair (28 Dec –)

Branch `swin` (from `extra-checks`, 76d398a; `main` merged in after the extra-checks merge).

- **28 Dec, Swin notebook 1** (`phase2-swin-training.ipynb`, commit 76d398a, 2 × T4, 8.8 h, one session): script 28 converted both Swin-B models (parity passed), then 03 → 04 → 15 on each (robust Swin on GPU 0: 460 min of training, 40 epochs; normal Swin on GPU 1: 372 min, early stop at 31). Section 4.26.
- **29 Dec, Swin notebook 2, session 1** (`phase2-swin-robustness.ipynb`, run p2s, commit ab8c4e9, 3.4 h): ASA timing runs on both Swins (4 images each); masking check `24` on the robust Swin only (169 min; the normal Swin left out to save quota, see section 5). `29` and the robust Swin's `22` ran out of T4 memory (`ResourceExhaustedError` at 16 images per attack batch: `29` holds all seven models on one GPU; DeepLIFT doubles the batch); the Swin notebooks now attack 4 images at a time (`SWIN_BATCH = 4`).
- **29 Dec, session 2** (commit d74c307, 11.3 h): ASA + DeepLIFT + Flow on the robust Swin (42 images, 255 min); 7 × 7 transfer `29` (150 images, 436 min, 46 min per attack for each Swin source); ASA on the normal Swin, stopped by the time limit and resumed.
- **30 Dec, session 3:** ASA on the normal Swin finished. Every row check passed in both reports. Section 4.27.
- **30 Dec – 1 Jan, Swin notebook 3, session 1** (`phase2-swin-extra-checks.ipynb`, run p2sx, account A, commit c2f8a07, 11.3 h, no smoke run): **no step finished.** The two GPUs started with the robust Swin's AutoAttack at 1/255 and 2/255; both passed APGD-CE (40 min; 12 and 46 of 100 images broken) and APGD-T (329 and 212 min; 13 and 46 broken) and were still in Square (5,000 queries, 4 images per batch, eager calls) when the session stopped; `37` saved nothing before the end of a budget, so the session is lost, and the part attacks, queued behind, never started. Changes: `37` saves its progress after every stage and continues from it, calls the network as one compiled graph, and runs Square on 32 images per batch (forward passes only); the notebook runs the short steps first and shares the steps between the GPUs by estimated time. The two stage counts above are not results (no Square, no summary) but agree with the masking check (13 and 46 %).
- Swin notebook 3, session 2: next.

---

## 3. Protocols and settings

| Item | Setting |
| --- | --- |
| Recognition model | Xception (ImageNet), 256 × 256 × 3 input in [0, 1], ArcFace head; base paper's recipe |
| Random split (base paper's model) | 60/20/20 over 300 classes, test split pinned to `splits/visob_test.csv` (13,868 images) |
| Cross-session split (new models) | train / validation = enrollment images, test = verification images; frames ≤ 1009; 300 classes; 17,114 / 5,365 / 22,407 images; 0 % of test images share a session bucket with training |
| Open set | 283 subjects outside the 300 classes, 44,306 images |
| Verification metrics | same-eye comparisons; EER, TAR at FAR 1 % and 0.1 %, rank-1; 1,000 bootstrap resamples |
| Attack budgets | 1/255, 2/255, 4/255, images rounded to 8 bits (base paper: float ε = 0.001) |
| Attacks | FGSM, BIM, MIM, PGD, CW (κ = 5); patch occlusion, monocle; adaptive BPDA-PGD and transform-robust PGD; `aas_pgd` (attention-scaled) for attention models |
| Defences | JPEG quality 75, 4-bit depth |
| Explanations | LayerCAM, Eigen-CAM at `block14_sepconv2_act` (8 × 8); ASA over part groups iris, sclera + caruncle, lid, brow, skin |
| Controls | same-budget sign noise; defence on clean image; defence on noisy image |
| New-model recipe | `configs/anatomy.yml`: cross-session recipe, epoch cap 40, early stopping patience 5, mask-loss weight λ = 1 |
| Phase 2 models | `rvit` / `cvit`: ViT-S + ConvStem (robust) and DeiT-S (normal), `vit_cls` head, blocks 0–8 frozen (`configs/vit_robust.yml`, `vit_clean.yml`); `rcnn` / `ccnn`: ResNet-50 robust (Salman2020Do_R50) and normal (torchvision), `rn_gap` head (average pool → Dense → ArcFace), stem and stages 1–3 frozen (`configs/rn_robust.yml`, `rn_clean.yml`); all else as `anatomy.yml`; seed 1 |
| Swin models | `rswin` / `cswin`: Swin-B (embed 128, depths 2-2-18-2, window 7, patch 4) robust (RobustBench `Liu2023Comprehensive_Swin-B`, ARES, l_inf 4/255) and normal (timm `swin_base_patch4_window7_224.ms_in1k`), `swin_gap` head (average pool → Dense → ArcFace); the 256 × 256 input is resized to 224 inside the model; patch embedding and stages 1–3 frozen (stage 4, final norm and head train; `configs/swin_robust.yml`, `swin_clean.yml`); all else as `rn_robust.yml`; seed 1 |
| Phase 2 explanations | ASA as in phase 1; DeepLIFT-Rescale (`22 --deeplift`), summed per part and scored on ASA's game; Shapley Flow (`22 --flow`): parts → feature-grid regions (+ class token for ViTs) → score, blur hiding |
| Phase 2 attacks | masking check `24` (100 images per model); transfer `29` (PGD and MIM, 20 steps, 1–8 of 255, with and without JPEG, 300 images, every source × target); ASA attacks and defences as in phase 1 |
| UBIPr data (phase 7) | Original release; 20's crops (from the annotated eye corners, VISOB-like 240 × 160; 1.3 × the corner distance wide, corner midpoint at 0.45 of the height): 10,198 crops, 10,161 usable, 254 persons, 507 eye classes |
| UBIPr split (`32`, seed 1) | classes = persons, both eyes pooled; 44 of the 88 persons with two sessions held out entirely (open set); every other person: session 1 → train / validation (whole eye × camera-distance groups, 20 % to validation), session 2 → test. 208 classes; 4,955 / 1,250 / 1,319 train / validation / test images; the test covers 44 classes (164 classes have no session 2); open set 2,630 images |
| UBIPr evaluation | `04` test accuracy (session 2 of the trained persons); `15 x1` verification, session-1 templates vs session-2 probes, same eye: `seen` (trained persons, like P2) and `unseen` (held-out persons, like P3) |
| UBIPr models | the four phase 2 models with the VISOB recipe and configs, ImageNet initialisation, seed 1 (`p2u_robust_r50_rn_gap`, `p2u_clean_r50_rn_gap`, `p2u_robust_vit_cls`, `p2u_clean_vit_cls`) |
| UBIPr masks (`33`) | UBIPr's own masks registered onto 20's crops: similarity from the mask's eye-opening ends to the annotated corners, refined by ECC (affine) on the crop region, SIFT + RANSAC as fallback; accepted if NCC ≥ 0.8 over the crop box and the mask's iris centre lies within 0.12 corner distances of the annotated iris (NCC ≥ 0.9 when the mask has no iris); parts iris, sclera, brow, skin (the lids count as skin; lid and caruncle empty, exact null players) |
| UBIPr explanations | as phase 2 (ASA with blur / mean / inpaint hiding, DeepLIFT, Shapley Flow; FGSM, PGD, BPDA-PGD through JPEG and bit depth at 1, 2, 4 of 255); images correct for all four models with an accepted mask, 3 per class (UBIPr's test has 44 classes) |
| AutoAttack (`37`) | APGD-CE (100 iterations) → APGD-T (targeted DLR, the 9 highest other classes) → Square (5,000 queries), each on the images still correct; FAB-T not run; every adversarial image rounded to 8 bits; the masking check's 100 images (1 per class, seed 2); 1, 2, 4 of 255; PGD (20 steps) on the same images |
| Part-restricted attacks (`34`) | PGD (20 steps) whose perturbation may only touch one ASA part group; **control** = the same region shifted to another place in the image (seeded, same shape and area, overlap with the part ≤ 0.1); **whole** = unrestricted; 2, 4, 8, 16, 32 of 255; p2c's 62 probe images; ASA (blur, margin, true class) on every attacked image |
| Mask stability (`35`) | 22 rerun with one part's border moved 3 px out or in (iris, sclera, lid, brow; 8 runs per model) on `rcnn` and `rvit`; PGD at 1 and 4 of 255, blur and mean hiding; 60 images; compared row by row with the unshifted run |
| Fairness (`36`, `39`) | VISOB: Individual Typology Angle over each image's skin pixels (mask class skin, eroded 3 px), per subject the median; UBIPr: gender from the annotations, test accuracy, PGD success and verification EER by gender, person-cluster bootstrap |

---

## 4. Results so far

### 4.1 Base paper's model (random split)

Test accuracy **97.96 %** (13,585 of 13,868), margin-free logits; reproduced exactly on 1 Dec. Because of the leakage (section 4.5), this number reproduces the base paper but does not measure generalisation.

Verification (notebook 4): P1, all same-eye pairs of the random-split test set (inflated, base-paper protocol only): EER 0.83 % [0.64, 1.02], TAR at FAR 1 % 99.2 %. **P3, 283 unseen subjects, enrollment templates vs verification probes: EER 8.10 % [7.71, 8.49], TAR at FAR 1 % 53.8 %, rank-1 38.8 %.** This P3 run kept frames numbered 1010 and up (42,364 enrollment images against 22,357 in the cross-session runs of section 4.8), so it is not exactly the protocol of the new models.

### 4.2 C1: the released attack code under-reports attack success

On the same model and the same 300 images at the paper's setting (ε = 0.001, float), corrected implementations give:

| Attack | Released code | Corrected |
| --- | --- | --- |
| BIM | 8 % | **74 %** |
| MIM | 30 % | **71 %** |

Causes: BIM, MIM and PGD skip the ε-ball projection or apply it only at the end; softmax is applied twice; the released "CW" is sign steps plus noise. This explains why the paper's BIM success rates (0.68–4.43 %) are implausibly low.

### 4.3 Attacks, explanations and defences on the base paper's model (notebook 4, 1 Dec)

600 correctly classified test images (2 per subject, seed 2; the same images as 25 and 27 Oct), 8-bit budgets of 1, 2 and 4 levels, learned eye masks, LayerCAM and Eigen-CAM explaining the true class (and the adversarial class when the prediction flips). CIs: 95 % subject-cluster bootstrap; tests: Wilcoxon on per-subject means, Holm-corrected.

**Attack success** (prediction flipped):

| Attack | 1/255 | 2/255 | 4/255 |
| --- | --- | --- | --- |
| PGD | 100 % | 100 % | 100 % |
| BIM | 100 % | 100 % | 100 % |
| MIM | 99.5 % | 100 % | 100 % |
| FGSM | 80.8 % | 85.7 % | 89.0 % |

CW (κ = 5, judged after 8-bit rounding): 100 % (27 Oct, without the confidence margin: 62.5 %). Patch occlusion at the iris: 54.8 %. Monocle: 52.3 % (placement: Haar 432, iris 168 images). Same-budget noise flips 0–0.5 %.

**C2, explanations move under attack:**

- In 42 of 42 white-box attack × budget × XAI × target × outcome groups (≥ 10 images), maps move more than under same-budget noise. LayerCAM Spearman with the clean map: 0.58–0.68 after successful attacks, against 0.94–0.99 under noise.
- **Failed attacks move the map too.** FGSM, LayerCAM, true class, failed attacks: 0.69 / 0.60 / 0.52 at 1 / 2 / 4 of 255, against 0.99 / 0.98 / 0.94 for noise on the same images (Holm p < 1e-10 at every budget). The explanation is disturbed even when the decision is not.
- **Iris mass of the true-class LayerCAM map** after the attack: FGSM 4/255 −0.100 [−0.120, −0.085]; FGSM 2/255 −0.097 [−0.116, −0.079]; PGD 2/255 −0.085 [−0.098, −0.069].
- **Skin mass** (outside every eye part) of the true-class map after successful white-box attacks: +0.038 to +0.082 (medians over 12 conditions); adversarial-class map +0.017 to +0.045; failed FGSM attacks −0.036 to −0.043. The true-class shift is larger than the adversarial-class shift in 12 of 12 conditions and larger than same-budget noise in 7 of 12; the adversarial-class shift exceeds noise in 0 of 12. After a successful attack, the evidence for the true identity leaves the iris; the evidence for the new identity stays close to where the clean evidence was.
- **Area-baseline null.** Part of the shift is the map spreading towards uniform: after successful attacks the true-class map closes 28–46 % of the gap to a uniform map (noise: 0 %); the null explains R² 0.29–0.90 of the attack-induced shift across 62 groups (chance 0.20). Clean LayerCAM maps put 0.40 of their mass on skin, which covers about 0.65 of the image (enrichment 0.60).
- Occlusion attacks are reported separately: the occluder hides part of the eye, so part of their shift is mechanical.

**C3, defences and explanations (non-adaptive attacks):**

- Label restoration falls with the budget: PGD + JPEG restores 54 % / 40 % / 6 % at 1 / 2 / 4 of 255; PGD + 4-bit depth 37 % / 20 % / 1 %; MIM at 2/255 or more ≤ 1 %; CW 90 % (JPEG) and 79 % (bit depth).
- The defence alone flips clean images (4-bit depth 4.7 %, JPEG 0.5 %) and moves clean maps (LayerCAM Spearman 0.92 for bit depth, 0.95 for JPEG).
- **A restored label is not a restored explanation.** Within attack × budget × defence conditions, maps of label-restored images are only slightly closer to the defended clean map than maps of not-restored images: LayerCAM +0.052 [+0.027, +0.075], Eigen-CAM +0.028 [+0.018, +0.037]. Pooling over conditions (the earlier analysis) inflates this to +0.171 and +0.079. Against the matched control (same-budget noise plus the same defence), restored maps are further from the defended clean map by 0.180 [0.164, 0.196] (LayerCAM) and 0.098 [0.087, 0.110] (Eigen-CAM), p < 1e-10.

**Superseded:** the 27 Oct run (heuristic masks) pointed the same way (true-class mass outside the ellipse +0.163 vs adversarial-class +0.006 at FGSM 4/255), but its masks agree poorly with hand labels (sclera IoU 0.17, section 4.7). Quote the 1 Dec numbers. The dropped detection result (C4): prediction alone AUROC 0.925, prediction + explanation 0.927.

### 4.4 Defences under adaptive attack (notebook 4, 300 images, one per subject)

Success after the defence (20 attack steps; Wilson 95 % CIs in `summary_adaptive_v2.json`):

| Attack | 1/255 JPEG | 1/255 bit depth | 2/255 JPEG | 2/255 bit depth | 4/255 JPEG | 4/255 bit depth |
| --- | --- | --- | --- | --- | --- | --- |
| PGD (defence unknown to the attacker) | 29 % | 50 % | 49 % | 71 % | 86 % | 99 % |
| BPDA-PGD | 99 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| Transform-robust PGD | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |

Neither JPEG (quality 75) nor 4-bit depth gives robustness against an attacker who accounts for it, even at one 8-bit level. After adaptive attacks, defended LayerCAM maps keep a Spearman of 0.59–0.64 with the defended clean map (non-adaptive PGD at 1/255 + JPEG: 0.85). Cost relative to PGD: BPDA 1.45×, transform-robust PGD 2.59×.

### 4.5 Data findings (dataset check, notebook 4)

- 134,258 images of 583 subjects (official VISOB 1.0: 550). Enrollment 88,552 images against 48,250 official; verification 45,706 against 46,797.
- **Synthetic frames confirmed.** Frames numbered 1010 and up make up 49.4 % of enrollment and 3.0 % of verification images. Of the 43,716 such enrollment frames, 22.6 % are transformed copies of genuine frames of the same bucket (rotated in 54 %, brightness or contrast changed in about 46 %) and 0.4 % near copies, against a 1.0 % flag rate on genuine frames. They are 2.9× sharper and 1.7× noisier than the genuine frames of their bucket (Wilcoxon p ≈ 0), and 83 % of their buckets jump from fewer frames straight to 1010.
- **Leakage in the base paper's random split:** 99.2 % of test images share a bucket (subject, device, light, eye, session) with training or validation images; 89.7 % have an adjacent frame there. 4,636 of the 13,585 correctly classified test images are enrollment frames numbered 1010 and up (990 of them copies).
- 22 exactly duplicated image pairs; one unreadable image (`iphone_day_light_short/verification_right_eye/3320/3320_1003_r_c.png`, open set), skipped.
- Consequence (decided 31 Oct, confirmed here): the cross-session protocol and `--max-frame 1009` for every new model.

### 4.6 Eye-part coverage (cross-session split, learned masks)

Share of the 256 × 256 model input, mean over images:

| Part | Train | Validation | Test | Present (≥ 0.5 % of image) |
| --- | --- | --- | --- | --- |
| skin | 0.653 | 0.654 | 0.653 | 100 % |
| iris | 0.118 | 0.118 | 0.122 | ~100 % |
| sclera | 0.093 | 0.091 | 0.098 | ~100 % |
| lid (upper) | 0.123 | 0.124 | 0.115 | 98 % |
| caruncle | 0.011 | 0.011 | 0.011 | 92 % |
| brow | 0.002 | 0.003 | 0.002 | **8–9 %** |

The brow lies outside most VISOB crops; brow results will not be interpreted.

### 4.7 E1: the learned eye masks agree with hand labels (60 images, 60 subjects)

| Part | Learned masks, IoU [95 % CI] | Fixed heuristic masks, IoU [95 % CI] |
| --- | --- | --- |
| iris (pupil included) | **0.953** [0.940, 0.964] | 0.519 [0.486, 0.553] |
| sclera | **0.874** [0.848, 0.899] | 0.172 [0.144, 0.202] |
| periocular (rest) | 0.985 [0.981, 0.989] | 0.820 [0.812, 0.829] |
| lid | 0.764 [0.700, 0.823] | — |
| caruncle | 0.686 [0.611, 0.760] | — |
| brow (8 images) | 0.153 [0.000, 0.403] | — |
| skin | 0.944 [0.930, 0.958] | — |

Learned minus heuristic IoU: iris +0.434 [0.401, 0.465], sclera +0.702 [0.657, 0.744], periocular +0.165; all p < 0.001 (Wilcoxon over subjects). Label QC: 0 of 60 files flagged.

**Caveat:** most labels were corrected from the model's prefill; a few were drawn from scratch. Without the pack's `sample.csv` the two cannot be separated, so these figures are an upper bound on the model's accuracy. **Resolved in phase 2 (section 4.17):** on 36 blind labels drawn from scratch the masks reach iris 0.873 and sclera 0.678; the prefill had inflated iris by about 0.08 and sclera by about 0.20. Quote section 4.17.

### 4.8 E2: the four heads compared (cross-session, seed 1)

Same backbone, data, recipe and evaluation; only the head between the 8 × 8 × 2,048 feature map and ArcFace differs.

| | `baseline` (base paper's head: Flatten + Dense) | `gap` (average pooling) | `attn` (learned attention pooling) | `attn_mask` (attention pulled to the eye) |
| --- | --- | --- | --- | --- |
| Parameters | 155.4 M | about 23 M | about 24 M | about 24 M |
| Epochs run / best epoch | 39 / 34 (stopped early) | 35 / 30 (stopped early) | 40 / 40 (cap) | 40 / 37 (cap) |
| Test accuracy (22,407 verification images) | 94.60 % | 97.15 % | 97.09 % ± 0.22 | 97.10 % ± 0.22 |
| P2 EER, training subjects | 2.43 % [2.00, 2.90] | 1.17 % [0.86, 1.53] | 1.09 % [0.77, 1.47] | 1.25 % [0.93, 1.62] |
| P2 TAR at FAR 1 % | 97.4 % | 98.8 % | 98.9 % | 98.7 % |
| **P3 EER, 283 unseen subjects** | **12.55 % [12.00, 13.08]** | **6.37 % [5.99, 6.74]** | **5.00 % [4.72, 5.32]** | **5.94 % [5.60, 6.28]** |
| P3 TAR at FAR 1 % | 50.8 % [49.1, 52.9] | 73.2 % [71.2, 75.1] | 77.1 % [75.4, 78.6] | 74.7 % [73.0, 76.4] |
| P3 rank-1 | 34.1 % | 66.6 % | 67.1 % | 66.1 % |
| Training time (one T4) | 350 min | 317 min | 370 min | 380 min |

- **The base paper's head generalises worst.** Its Flatten layer gives every one of the 64 cell positions its own 2,048 × 1,024 weights (134 M of its 155 M parameters). It overfits: training accuracy 98.9 % against 91.3 % on validation (validation loss 3.77, against 1.94 for `gap`). On unseen subjects its EER is twice that of any pooling head (12.6 % against 5.0–6.4 %); on training subjects, twice as well (2.4 % against 1.1–1.3 %).
- **Pooling heads are 6.5 × smaller and better.** Averaging over cells (`gap`) already halves the open-set EER.
- **Learned attention helps further:** `attn` beats `gap` on unseen subjects (5.00 % [4.72, 5.32] against 6.37 % [5.99, 6.74], intervals apart).
- **Mask supervision gives part of that back:** `attn_mask` (5.94 % [5.60, 6.28]) is between `attn` and `gap`, its interval overlapping `gap`'s. On training subjects all three pooling heads are equal within their intervals. Notebook 3 (section 4.9) is consistent with this: `attn` puts the largest share of its evidence on skin (0.625) and `attn_mask` moves about 0.05 of it to the lid and sclera, while its attention map, pulled onto the eye, no longer reflects what the decision rests on.
- The mask loss (KL between the attention map and the eye region) fell from 0.22 to 0.045 in training and from 0.12 to 0.048 on validation: the attention of `attn_mask` is anchored on the eye without overfitting.
- `attn` and `attn_mask` reached the 40-epoch cap with validation loss plateaued (`attn`: −0.01 over its last 10 epochs at the minimum learning rate); `baseline` and `gap` stopped early.
- For reference, the base paper's original model (random split, synthetic frames kept in the templates) has a P3 EER of 8.10 % (section 4.1); the protocols differ, so the like-for-like comparison is the `baseline` column.
- Confidence intervals are over test images and subjects, not over training runs: one seed per model.

### 4.9 E3: Anatomical Shapley Attribution and the gradient-masking check (notebook 3, 2 Dec)

96 test images (one per subject) that `attn_mask`, `attn` and `baseline` all classify correctly; 51 conditions per image (clean, noise, FGSM / PGD / attention-scaled PGD at 1, 2, 4 of 255, BPDA-PGD through each defence, JPEG and 4-bit depth); exact Shapley values over five part groups (iris; sclera + caruncle; upper lid; brow; skin) with three ways of hiding a part (blur, mean colour, inpainting). Score: the margin of the true class. Brow present in 10 of 96 images: not interpreted. CIs: subject-cluster bootstrap; tests: Wilcoxon, Holm.

**Gradient-masking check (`24`, 100 images per model): no flags for any model.** PGD succeeds on 100 % of images at 1/255 with 10, 50 and 200 steps and at every budget up to 255; attention-scaled and random-restart PGD also 100 %; no zero or non-finite gradients; attention never saturates. The three models are equally non-robust (100 % at one 8-bit level), and the attack numbers of all three are trustworthy.

**Attention statistics on clean images:** `attn` concentrates its attention (largest cell weight 0.22 of 64 cells, normalised entropy 0.60); `attn_mask` spreads it over the eye (largest weight 0.046, entropy 0.81). PGD flattens the attention of `attn` (0.22 → 0.17) and leaves that of `attn_mask` unchanged.

**Where each model's evidence lies on clean images** (median share of |phi|, blur hiding):

| Part | `attn` | `attn_mask` | `baseline` |
| --- | --- | --- | --- |
| skin | 0.625 | 0.571 | 0.587 |
| iris | 0.128 | 0.128 | 0.150 |
| sclera + caruncle | 0.083 | 0.125 | 0.100 |
| upper lid | 0.062 | 0.112 | 0.040 |
| brow | 0.012 | 0.023 | 0.031 |

Mask supervision moves about 0.05 of the evidence from skin to lid and sclera; skin still carries the majority in every model. (Medians; per-part CIs of the clean shares are in `phi_shift_all_models.csv`.)

**Under attack, every part turns against the true identity.** The true-class score becomes negative, so part shares change sign. PGD at 1/255, blur, share minus the same-budget noise control: `attn` skin −1.07 [−1.12, −1.02], iris −0.37 [−0.42, −0.34], sclera −0.28 [−0.32, −0.25], lid −0.11; `attn_mask` skin −1.03, iris −0.36, sclera −0.27, lid −0.13; `baseline` skin −0.89 [−0.95, −0.82], iris −0.33 [−0.39, −0.28], sclera −0.25. Relative to their clean share, iris (about 2.9×) and sclera (about 3.4×) flip hardest. Iris, sclera and skin shifts are significant (Holm p < 0.05) under every hiding method; lid shifts mostly; brow never.

**Faithfulness (deletion curves, clean images, blur; lower AUC = the score falls sooner when parts are removed in the method's order):**

| Model | ASA | LayerCAM | Eigen-CAM | attention | random order |
| --- | --- | --- | --- | --- | --- |
| `baseline` | 0.117 | 0.183 | 0.177 | — | 0.379 |
| `attn` | 0.065 | 0.335 | 0.083 | 0.277 | 0.366 |
| `attn_mask` | 0.175 | 0.469 | 0.231 | **0.518** | 0.416 |

ASA is the most faithful in every model (caveat: its deletion curve uses its own game, which favours it). **The mask-supervised attention map is less faithful than a random order** (0.518 vs 0.416; Holm p = 0.007): its part ranking disagrees with the Shapley values (rank agreement −0.40 [−0.40, −0.20]). Pulling attention onto the eye makes the attention map look anatomical, but the decision still rests mostly on skin: **plausible, not faithful**. For `attn`, the attention map agrees with ASA (+0.40) and beats the random order under mean and inpaint hiding.

**Heatmaps disagree with what drives the score.** Jensen–Shannon divergence between maps (0 = same, 1 = disjoint), clean images: ASA vs KernelSHAP on the same parts 0.035–0.047; ASA vs LayerCAM 0.42–0.60; ASA vs Eigen-CAM 0.27–0.44. In the two attention models, LayerCAM and Eigen-CAM also disagree with each other (0.70–0.80; 0.05 for `baseline`): their layer sits before the attention pool, so they miss what the pool does.

**Exact vs sampled Shapley.** KernelSHAP on the same parts with half the coalitions (16 of 32) costs 8 instead of 16 forward passes (0.12 s vs 0.13 s per image and condition) and is off by 46–59 % of the mean |phi| on clean images (relative MAE), with the wrong sign for 17–21 % of parts; LIME 60–64 % and 19–24 %. Pixel-patch KernelSHAP needs 500 passes (4.3 s, 33× slower) and is not closer. Exact attribution over anatomical parts costs about what an approximation costs.

**Sensitivity to the hiding method.** Part rankings from blur and from mean / inpaint hiding agree only moderately (Spearman 0.40); mean and inpaint agree more (0.60–0.80, partly by construction). Conclusions above are those that hold under all three.

**Defences do not restore the attribution.** Distance of the defended attribution from the defended clean one, minus the same for noise + defence: PGD 1/255 + JPEG +0.41 to +0.52 (all models), BPDA-PGD through JPEG +0.90 to +1.07; p < 1e-10 everywhere.

**Verification (`baseline`, cosine with a clean template):** after PGD at 1/255 the genuine score falls from 0.96 to 0.20, the level of an impostor (0.195); impostor scores do not move. The untargeted attacks make a person look like a stranger; they do not make strangers match.


### 4.10 D1: adversarial fine-tuning of the attention model (notebook 5, 2–3 Dec)

Script `25_adversarial_finetune.py`: start from the trained `attn` (or `attn_mask`), train on adversarial images made on the fly (margin loss on margin-free logits); after every epoch attack 512 validation images with FGSM and PGD-10 and keep the epoch with the best PGD accuracy.

| Run | Trainable layers | Recipe | PGD acc. (val.) | Clean test acc. | P3 EER |
| --- | --- | --- | --- | --- | --- |
| `attn` (no adversarial training) | from layer 100 | – | 0 | 97.1 % | 5.0 % |
| 1: `attn_at` | from layer 100 (as 03) | FGSM, random start, 2/255, Adam 5e-5, 8 epochs | 0 in all epochs (FGSM acc. 1–7 %) | 80.0 % | 17.5 % |
| 1: `attn_mask_at` | from layer 100 | as above, mask loss on the attacked image | 0 in all epochs | 79.4 % | 31.4 % |
| 2: `attn_rob1` | all, batch norm included | PGD-3, 1/255, Adam 1e-4, 10 epochs | ≤ 1 % (clean 0.2 %) | 0.5 % | 50 % |
| 2: `attn_rob2` | all, batch norm included | FGSM, 2/255, Adam 1e-4, 10 epochs | ≤ 1 % (clean 0.2–1 %) | 0.6 % | 49 % |

**Reading.** With the base paper's fine-tuning set-up (early layers frozen) adversarial training gives no robustness and costs 17 points of clean accuracy: the frozen entry and middle flow, where a small pixel change takes hold, cannot change. Training every layer destroyed the model in the first epoch, the known collapse of fine-tuning a Keras model whose batch-norm layers switch to batch statistics, at a learning rate (1e-4) too high for all 22 M weights. This is a configuration failure, not evidence about adversarial training, and is reported as such; a robust model was not obtained within the compute available (sections 5, 6).

### 4.11 C4: explanation-consistency detection (pilot and notebook 7, 3 Dec)

**Detector.** For an input x: predict its class c; explain c with ASA (exact Shapley values of iris, sclera + caruncle, lid, brow, skin; margin score; blur hiding); JPEG-compress x (quality 75), predict and explain again; score = L1 distance between the two part-share vectors. The true identity is never used and nothing is fitted to attacked images.

**Set-up (notebook 7).** 300 test images (one per subject, correct for both models, with a pool mask) on `attn` and `baseline` (the base paper's head, cross-session). Benign probes: clean images and same-budget sign noise. Attacks at 1, 2, 4/255: PGD, attention-scaled PGD (`attn` only), BPDA-PGD through JPEG, BPDA-PGD through 4-bit depth, transform-robust PGD through both squeezers. Detectors: label change under JPEG; Feature Squeezing with JPEG (softmax L1) and with JPEG + bit depth (max); PASA-style noise sensitivity (prediction and ASA under Gaussian noise σ = 4/255); LayerCAM part-mass consistency; ASA consistency. Threshold at 5 % false alarms from half of the subjects' benign probes, applied to the other half (20 random halvings; realised held-out false-alarm rate 4.9–6.0 % for every detector); ties broken at random.

**Detection rate at 5 % false alarms, `attn`:**

| Attack | Level | Label change | Feature Squeezing | PASA-style | LayerCAM | **ASA** |
| --- | --- | --- | --- | --- | --- | --- |
| PGD | 1/255 | 41 % | 55 % | 32 % | 49 % | **74 %** |
| PGD | 2/255 | 35 % | 42 % | 20 % | 44 % | **70 %** |
| PGD | 4/255 | 6 % | 6 % | 2 % | 28 % | **29 %** |
| attention-scaled PGD | 1/255 | 38 % | 50 % | 28 % | 51 % | **77 %** |
| attention-scaled PGD | 2/255 | 23 % | 28 % | 19 % | 49 % | **67 %** |
| attention-scaled PGD | 4/255 | 3 % | 4 % | 1 % | 23 % | **22 %** |

ASA minus Feature Squeezing (paired subject bootstrap, 1,000 resamples): PGD +19 [+12, +27], +26 [+15, +34], +21 [+13, +31] points at 1, 2, 4/255; attention-scaled PGD +28 [+20, +35], +39 [+30, +47], +18 [+9, +28]. ASA minus LayerCAM: +25 [+16, +35] and +25 [+14, +37] for PGD at 1 and 2/255, no difference at 4/255.

**`baseline` (the base paper's head), PGD:** ASA 40 %, 54 %, 34 % at 1, 2, 4/255; Feature Squeezing 59 %, 56 %, 27 %. ASA minus Feature Squeezing −20 [−32, −5], −3 [−14, +8], +7 [−3, +16].

**AUROC** (all attacks pooled, `attn`, 1/255): ASA 0.785 [0.763, 0.807], Feature Squeezing 0.784 [0.757, 0.809]; PGD alone 0.931 vs 0.937. As on 31 Oct, ranking quality over all thresholds ties prediction-only detection at 1/255; ASA's advantage is at the low false-alarm operating point and at larger budgets (all attacks, 4/255: 0.674 vs 0.621).

**Adaptive attacks (`attn`, detection rate at 5 % false alarms):**

| Attack | Level | ASA (JPEG) | ASA (JPEG + bit) | Feature Squeezing (JPEG + bit) | PASA-style |
| --- | --- | --- | --- | --- | --- |
| BPDA through JPEG | 1/255 | 7 % | 13 % | 32 % | 25 % |
| BPDA through JPEG | 4/255 | 3 % | 2 % | 1 % | 1 % |
| through both squeezers | 1/255 | 21 % | 10 % | 49 % | 24 % |
| through both squeezers | 4/255 | 6 % | 2 % | 10 % | 1 % |

An attack built through JPEG passes the JPEG-based ASA detector. Feature Squeezing's higher rates at 1/255 come from images the attack did not get through bit depth (46 % of "both" images at 1/255 still change label under bit depth); at 4/255, where the attack gets through both squeezers, every detector is at or near the false-alarm rate. Bit-depth explanations are noisy: combining them with JPEG (max) is weaker than JPEG alone on standard attacks.

**Reading.**
1. Exact part attributions make a better attack detector than the prediction or a gradient heatmap on the attention model: 19–39 points over Feature Squeezing and 17–26 over LayerCAM at 1–2/255, at the same false-alarm rate. Faithfulness of the explanation (section 4.9) carries over to its use in a defence.
2. The gain depends on the model: on the base paper's head (Flatten + 1024-unit dense layer) Feature Squeezing is better at 1/255 and equal at 2/255.
3. The detector is not robust: an attacker who builds the attack through the squeezer defeats it, as for every detector tested here and as Carlini & Wagner (2017) found for detectors in general. Claimed: the best detector of standard attacks on the attention model; not claimed: a defence against adaptive attacks.
4. The pilot (96 images) overstated the margin over Feature Squeezing at 1/255 (87 % vs a label-change baseline); the 300-image run with the softmax baseline is the result to report.

### 4.12 P1: the phase 2 models (cross-session, seed 1)

Same data, split, recipe and evaluation as section 4.8; only the backbone and its ImageNet weights differ.

| | `rvit` robust ViT-S | `cvit` normal ViT-S | `rcnn` robust ResNet-50 | `ccnn` normal ResNet-50 | `attn` (phase 1, Xception) |
| --- | --- | --- | --- | --- | --- |
| ImageNet weights | adversarially trained, l_inf 4/255 | standard | adversarially trained, l_inf 4/255 | standard | standard |
| Weight parity with the original (max logit diff.) | 1.4e-5 | passed | 6.7e-6 | 5.7e-6 | – |
| Epochs run / best | 36 / 31 | 36 / 31 | 39 / 34 | 23 / 18 | 40 / 40 |
| Test accuracy (22,407 images) | 89.3 % | 92.9 % | 93.9 % | **97.0 %** | 97.1 % |
| P2 EER | 3.10 % | 2.37 % | 1.98 % | **0.86 %** | 1.09 % |
| **P3 EER, 283 unseen subjects** | 6.14 % | 6.17 % | 4.79 % | **3.99 %** | 5.00 % |
| P3 TAR at FAR 1 % | 71.3 % | 68.8 % | 79.7 % | **82.6 %** | 77.1 % |
| P3 rank-1 | 61.1 % | 61.5 % | 66.2 % | **74.5 %** | 67.1 % |
| Training time (one T4) | 340 min | 339 min | 343 min | 224 min | 370 min |

- **Robust pre-training costs clean accuracy:** 3.6 (ViT) and 3.1 (ResNet) points of test accuracy; P2 EER +0.7 and +1.1 points. On unseen subjects the cost is smaller (ViT: equal; ResNet: +0.8 points).
- **The normal ResNet-50 is the best open-set model of the project** (P3 EER 3.99 %, against 5.00 % for `attn`). The ViTs, with 9 of 12 blocks frozen, are below the ResNets.
- One seed per model; CIs in `verification_summary_*.json` are over images and subjects, not training runs.

### 4.13 P1: robustness, and the gradient-masking check (`24`, 100 images per model)

PGD success at budgets of 1, 2, 4, 8 levels of 255 (20 steps; Wilson CIs in the summaries):

| Model | 1/255 | 2/255 | 4/255 | 8/255 | 10 → 200 steps, 5 restarts | Flags |
| --- | --- | --- | --- | --- | --- | --- |
| `rcnn` robust ResNet | **14 %** | **44 %** | **86 %** | 100 % | unchanged | none |
| `rvit` robust ViT | **17 %** | **48 %** | **91 %** | 100 % | unchanged | none |
| `ccnn` normal ResNet | 100 % | 100 % | 100 % | 100 % | – | none |
| `cvit` normal ViT | 100 % | 100 % | 100 % | 100 % | – | none |
| `attn` (phase 1, section 4.9) | 100 % | 100 % | 100 % | 100 % | – | none |

- **Robustness follows robust pre-training, not the architecture.** The robust CNN and the robust ViT are equally hard to attack (intervals overlap at every budget); both normal models fall at one 8-bit level, as every phase 1 model did.
- **The robustness is real.** More steps (10, 50, 200) and random restarts do not raise success; success reaches 100 % at large budgets; gradients are finite and non-zero (no images with all-zero gradient). This survives fine-tuning on VISOB with stages 1–3 (ResNet) or blocks 0–8 (ViT) frozen.
- **Verification:** after PGD at 1/255 the genuine cosine of `ccnn` falls from 0.96 to 0.13, impostor level (0.14); that of `rcnn` falls from 0.97 to 0.94 (2/255: 0.78; 4/255: 0.36). Impostor scores do not move (untargeted attacks).
- Earlier messages quoted the robust ViT as 15 / 50 / 96 %: those were the ASA run's images; the like-for-like numbers are the `24` numbers above.

### 4.14 P2: transfer attacks (5 × 5, 300 images, `29`)

PGD success on the target, without a defence (rows: model the attack was made on):

| source → target | rvit | cvit | attn | rcnn | ccnn |
| --- | --- | --- | --- | --- | --- |
| **1/255** rvit | *20 %* | 4 % | 0 % | 2 % | 1 % |
| cvit | 0 % | *100 %* | 0 % | 0 % | 0 % |
| attn | 0 % | 4 % | *100 %* | 0 % | 2 % |
| rcnn | 3 % | 3 % | 1 % | *10 %* | 1 % |
| ccnn | 0 % | 4 % | 0 % | 0 % | *100 %* |
| **8/255** rvit | *100 %* | 78 % | 62 % | 34 % | 57 % |
| cvit | 1 % | *100 %* | 9 % | 1 % | 13 % |
| attn | 2 % | 19 % | *100 %* | 1 % | 24 % |
| rcnn | 38 % | 69 % | 65 % | *99 %* | 74 % |
| ccnn | 1 % | 19 % | 12 % | 1 % | *100 %* |

- **Attacks made on robust models transfer; attacks made on normal models do not**, for both architectures (8/255: robust sources 34–78 %, normal sources ≤ 24 %; MIM the same pattern). This fits the view that robust models' perturbations follow image features rather than model-specific noise.
- **Robust targets are hard to reach from outside:** attacks from normal sources fool `rvit` or `rcnn` on ≤ 1.7 % of images at every budget (PGD; MIM ≤ 3.3 %); robust-to-robust transfer at 8/255 is 34–38 %.
- **JPEG alone (non-adaptive)** stops most PGD at 1/255 on normal models (self-success with JPEG: `ccnn` 10 %, `attn` 41 %, `cvit` 58 %) and changes little on robust ones (`rcnn` 8 %, `rvit` 17 %). Under BPDA (attack through the defence) this protection disappears (sections 4.4, 4.15).
- The ViT-only matrix of 18 Dec (`p2`, 3 × 3) is superseded by this one.

### 4.15 P3: explanations under attack and defence on the phase 2 models

ASA as in section 4.9 (five part groups, three hiding methods, margin score, same-budget noise controls), DeepLIFT and Shapley Flow. ViTs and `attn`: run p2c, 62 images; ResNets: run p2r, 48 of the same images (those correct for all five models). Row checks (efficiency, flow sums, verification rows, counts) passed in all five reports.

**Failed attacks on robust models leave the part attribution unchanged.** `rcnn`, PGD 1/255 (47 of 48 failed), share minus noise control: iris −0.003 [−0.024, +0.016], sclera −0.005, lid +0.006, skin −0.041 (all Holm p ≥ 0.18); Shapley Flow region routes unchanged as well. `rvit`: the same for the region routes, but its class-token route drops (section 4.16). On normal models every attack succeeds and every part turns against the true identity, as in phase 1 (`ccnn` PGD 1/255, blur: iris −0.373, sclera −0.232, skin −1.056; all Holm p < 1e-7).

**Defences restore labels, not explanations (all five models).** Distance of the defended attribution from the defended clean one, minus noise + defence (blur):

| Model | PGD 1/255 + JPEG | BPDA-PGD through JPEG, 1/255 |
| --- | --- | --- |
| `rcnn` | +0.078 [+0.060, +0.099] | +0.099 [+0.071, +0.131] |
| `rvit` | +0.171 [+0.135, +0.214] | +0.178 [+0.139, +0.224] |
| `ccnn` | +0.128 [+0.078, +0.188] | +0.968 [+0.869, +1.059] |
| `cvit` | +0.585 [+0.504, +0.665] | +1.086 [+1.026, +1.140] |

All Holm p < 1e-8. On robust models the attack moves the attribution little in the first place (attack distance about 0.10–0.18), and the defence leaves it there. On `rvit`, JPEG restores the label of only 8 % / 2 % / 3 % of PGD images at 1 / 2 / 4 of 255 (`attn`: 51 % at 1/255; p2b); BPDA removes restoration on every model.

**Faithfulness (deletion AUC, clean images, blur; lower = better; rank agreement with ASA in brackets):**

| Model | ASA | DeepLIFT | LayerCAM | Eigen-CAM | random order |
| --- | --- | --- | --- | --- | --- |
| `rcnn` | 0.117 | **0.205** (0.80) | 0.257 (0.65) | 0.251 (0.65) | 0.480 |
| `rvit` | 0.116 | **0.237** (0.60) | 0.333 (0.31) | 0.311 (0.40) | 0.369 |
| `ccnn` | 0.048 | 0.158 (0.60) | **0.093** (0.80) | 0.099 (0.75) | 0.355 |
| `cvit` | 0.092 | 0.177 (0.40) | 0.178 (0.40) | **0.130** (0.75) | 0.298 |

ASA remains the most faithful (its curve uses its own game, which favours it). **After ASA, DeepLIFT is the most faithful on the two robust models; on the two normal models the CAMs are.** This matches the known observation that robust models have more meaningful input gradients. Part rankings from blur and mean hiding agree more on the ResNets (true class, Spearman 0.60 `rcnn`, 0.80 `ccnn`) than in phase 1 (0.40).

**Exact vs sampled Shapley** (ResNets, clean, blur): KernelSHAP on parts with half the coalitions is off by 45–50 % of mean |phi|, LIME by 66–70 %, at the same cost; as in phase 1.

### 4.16 P3: three levels of one explanation (ASA → Shapley Flow → DeepLIFT)

The three methods are presented as levels of one explanation, not as an ensemble: **ASA** says which eye parts matter (exact Shapley values over five parts); **Shapley Flow** says how each part's evidence reaches the score (through the features of which region, or the ViT class token) and sums exactly to ASA; **DeepLIFT** gives pixel detail inside the parts and is exact only where the network allows it.

- **Shapley Flow totals equal ASA in every row** (max gap 1e-5, all five models).
- **Where the evidence passes (clean, blur, share of v_full − v_empty):** the ViTs route 80 % (`rvit`) and 86 % (`cvit`) through the class token; `attn` through iris cells 44 %, sclera 33 %, skin 23 %, lid 1 %, and only about 23 % of the iris's own credit passes through iris cells; the ResNets through skin regions 42–52 %, iris 24–28 %, sclera 21–25 %, lid 2 %.
- **Successful attacks reverse the main route** in every model (`ccnn` PGD 1/255: skin route −1.09, iris −0.44; `cvit`: class token −1.69).
- **New finding on the robust ViT:** after failed attacks the region routes and locality do not change, but the class-token route drops by 0.06–0.11 at 1/255 (Holm p ≤ 0.0014) and about 0.2 at 2/255: the attack disturbs how the evidence is pooled before it can flip the decision. The robust ResNet has no class token and shows no such change.
- **DeepLIFT exactness:** summation gap (|sum of contributions − (output − reference output)| / |difference|) median 1e-6 on both ResNets (ReLU, inference batch norm, max pool with Captum's rule, residual adds); 60–90 % on the ViTs (LayerNorm, softmax). On `attn`, keeping the attention pool in the head block made the sums exact but its ranking worse (rank agreement 0.80 → 0.35; deletion AUC 0.337 vs random 0.363); a max-pool-only ablation is open.

### 4.17 P4: eye masks on blind labels; SAM 2.1 and SAM 3 (23 Dec)

36 images of 36 subjects (2 per device × light × eye), labelled from scratch by one annotator (no prefill), none from the 60 phase 1 images; QC: 0 of 36 flagged. All maps compared at 256 × 256; mean IoU with subject-cluster CIs.

| Part | DeepLabV3 (masks used by ASA) | SAM 2.1, prompted from DeepLabV3 | SAM 3, text prompts | Heuristic (phase 1) |
| --- | --- | --- | --- | --- |
| iris (pupil incl.) | **0.873** [0.857, 0.889] | 0.882 [0.868, 0.896] | 0.246 [0.124, 0.374] | 0.488 [0.446, 0.529] |
| sclera | **0.678** [0.639, 0.712] | 0.687 [0.651, 0.720] | 0.000 | 0.220 [0.173, 0.273] |
| periocular (rest) | **0.947** [0.934, 0.957] | 0.939 [0.927, 0.948] | 0.778 | 0.820 [0.805, 0.836] |
| upper lid | 0.500 [0.418, 0.579] | 0.511 [0.427, 0.586] | 0.400 | – |
| caruncle | 0.504 [0.440, 0.568] | 0.571 [0.504, 0.636] | 0.000 | – |
| skin | 0.860 [0.833, 0.884] | 0.830 [0.800, 0.856] | 0.627 | – |

- **The masks behind ASA are validated without anchoring.** Against phase 1's mostly prefilled labels (section 4.7: iris 0.953, sclera 0.874) the blind figures are lower by about 0.08 (iris) and 0.20 (sclera): the prefill inflated agreement, as suspected. Learned minus heuristic: iris +0.385, sclera +0.459, periocular +0.127 (all p < 0.001).
- **SAM 2.1** (`facebook/sam2.1-hiera-large`; per class: the box of DeepLabV3's mask, a click inside each of its two largest pieces, negative clicks on other parts in the box) changes iris, sclera and lid by about +0.01 (not significant), caruncle by +0.068 (p = 0.00015), skin by −0.030 and periocular by −0.009. ASA's masks do not depend on which of the two segmenters draws them; no ASA rerun with SAM masks was needed.
- **SAM 3** (`facebook/sam3`, text only: "iris", "sclera", "eyelid", "eyebrow", "caruncle", score ≥ 0.5) found no sclera or caruncle in any image, the iris in 12 of 36 (good masks when found), marked the lower lid as eyelid in some images, and marked a brow in 17 images that have none. A general text-prompted segmenter does not replace a periocular one. A rerun with other phrases and threshold 0.3 was prepared; SAM was then dropped (25 Dec).
- Brow: present in 4–5 images; not interpreted. Lid and caruncle IoU about 0.5: thin parts with soft boundaries; a second annotator would show how much of this is label noise (open).

### 4.18 P5: an explanation-based warning of failed attacks (negative, `30`, 23 Dec)

Question: on the robust ViT most attacks fail; can the explanation alone tell that an image was attacked? Probe-only scores from p2c's rows (no true label): margin (−v_full), class-token route (Shapley Flow), locality, ASA vs DeepLIFT and ASA vs LayerCAM disagreement; and margin + one score (logistic regression, out of fold over 5 subject folds). AUROC with subject-cluster bootstrap. `rvit`, failed PGD at 1/255 (53 images): margin 0.74, class-token route 0.58, locality 0.55, ASA vs DeepLIFT 0.52, margin + class-token route 0.70; at 2/255 margin 0.87, class-token route 0.57. **No explanation score beats the model's own margin, alone or combined.** Reported as one sentence in the paper.

### 4.19 UBIPr: the official masks on our crops (`33`, 26–27 Dec)

Masks were made for the 979 test crops (session 2) that at least one of the four models classifies correctly.

| Outcome | Crops |
| --- | --- |
| accepted | **466 (48 %)** |
| no eye image in `ubipr1` under the expected name | 279 |
| registered, NCC < 0.8 | 214 |
| registered, mask iris off the annotated iris | 19 |
| no registration | 1 |

- **Accepted masks fit almost exactly:** NCC over the crop box median 0.996 (quartiles 0.994–0.997, minimum 0.801); mask iris centre 0.039 corner distances from the annotated iris (median; maximum 0.104). 420 were registered from the eye corners + ECC, 46 needed the SIFT start.
- **Coverage is the limit, not the fit:** 28 % of the requested crops have no eye image in the segmentation release under the expected name (the release and the Original do not hold the same session-2 photographs, and the indices do not always match), and most rejected registrations correlate at 0.5–0.8, consistent with a different photograph under the same name. 28 of the 41 persons in the request have at least one accepted mask.
- **Mean part area in the model input:** iris 13.6 %, sclera 5.8 %, eyebrow 0.02 % (20's crop leaves the brow out). On UBIPr, ASA therefore effectively has three players (iris, sclera, skin); brow is not interpreted, and lid and caruncle do not exist in the masks.
- Tests (`tests/test_ubipr_masks.py`): on synthetic photographs the registered masks match labels drawn directly in the photo (pixel accuracy > 0.97, part IoU > 0.85), the `_L` / `_R` naming rule is used, and an eye image of another photograph with another gaze is rejected.

### 4.20 UBIPr: the four phase 2 models trained on UBIPr (`32`, notebook 2, 26 Dec)

Same recipe and configs as section 4.12; trained from ImageNet weights (not from the VISOB models).

| | `rcnn` robust ResNet-50 | `ccnn` normal ResNet-50 | `rvit` robust ViT-S | `cvit` normal ViT-S |
| --- | --- | --- | --- | --- |
| Epochs run / best | 33 / 28 (early stop) | 28 / 23 (early stop) | 40 / 40 (cap) | 40 / 40 (cap) |
| Validation accuracy (held-back session-1 groups) | 96.4 % | **97.6 %** | 88.4 % | 92.8 % |
| **Test accuracy (session 2, 1,319 images, 44 persons)** | 53.0 % | **67.7 %** | 45.4 % | 56.1 % |
| `seen` EER (44 trained persons) | 13.4 % [9.3, 17.7] | **8.1 %** [4.4, 12.2] | 17.9 % [12.5, 24.2] | 13.0 % [9.2, 16.7] |
| **`unseen` EER (44 held-out persons)** | 17.0 % [13.2, 21.3] | **13.0 %** [9.7, 17.2] | 20.0 % [15.0, 25.5] | 18.0 % [13.4, 22.7] |
| `unseen` TAR at FAR 1 % | 46.1 % | **55.0 %** | 33.7 % | 38.8 % |
| Training time (one T4) | 70 min | 59 min | 93 min | 95 min |

- **The ranking is VISOB's:** the normal ResNet is best and the robust models are last; robust pre-training costs 14.7 (ResNet) and 10.7 (ViT) points of test accuracy, against 3.1 and 3.6 on VISOB.
- **The session change is the difficulty:** on held-back session-1 groups the models reach 88–98 %; on session 2, 45–68 %. Camera distance and glasses change little (subset tables in `verification_metrics_*.csv`).
- **The split's limit:** only 88 of 254 persons have a session 2. `32` held out half of them (44; 50 were asked for), so the closed-set test rests on the other 44; the remaining 164 classes are trained on but cannot be tested. Test accuracy has a margin of about ± 2.7 points (95 %).
- These numbers are not comparable with published UBIPr results, which mostly compare all images of a person with each other (same-session pairs included) or use one frontal image per eye, session and distance. For that comparison the training notebook also runs `15 --x1-protocol alonso2025` (27–28 Dec, below).

**The pairing of Alonso-Fernandez et al. 2025** (`15 --x1-protocol alonso2025`: one frontal image per eye, session and distance; session 1 against session 2, within and across distances; both eyes one identity, left-eye crops flipped; 437–438 images, about 4,400 genuine and 113,000 impostor comparisons per part):

| | `rcnn` | `ccnn` | `rvit` | `cvit` |
| --- | --- | --- | --- | --- |
| `seen` EER (44 trained persons) | 8.6 % [5.3, 11.7] | **4.3 %** [2.0, 6.6] | 12.2 % [8.2, 16.4] | 7.8 % [5.1, 10.5] |
| **`unseen` EER (44 held-out persons)** | 13.9 % [11.4, 16.4] | **11.6 %** [9.5, 14.0] | 17.8 % [14.7, 20.9] | 16.5 % [13.5, 18.9] |
| `unseen` TAR at FAR 1 % | 55.0 % | **60.1 %** | 45.2 % | 46.6 % |
| `unseen` EER, same distance / across distances | 18.2 / 12.9 % | 14.9 / 10.7 % | 23.2 / 16.5 % | 20.7 / 15.3 % |

- Frontal images help (unseen EER 1.4–3.5 points lower than with every image), and the model ranking stays the same.
- **Not competitive with published UBIPr results on this pairing:** Alonso-Fernandez et al. 2025 report 1.31 % for their fused CNNs, and the earlier works they list reach about 2–16 % (for example, an off-the-shelf ResNet-50 at 8.53 %). Differences that may explain part of the gap: our crops are the corner-based, VISOB-like ones of 20, not their squares of 7.6 sclera radii around the sclera centre; our models are fine-tuned on 208 classes, 164 of them with one session only, from ImageNet; our `unseen` part has 44 persons, theirs all 86 with two sessions. The UBIPr models serve as a replication testbed for the robustness and explanation findings, not as a UBIPr state of the art.
- Script 15's `caveat` column in these files is the generic zero-shot text ("a VISOB model on ubipr images"); here the models are the UBIPr-trained `p2u_*` ones.
- Both ViTs stopped at the 40-epoch cap; kept for comparability with VISOB.

### 4.21 UBIPr: robustness and transfer (`24`, `29`, notebook 3, 27 Dec)

PGD success (`24`, 20 steps; 100 images per model, 95 for `rvit`; 3 per class):

| Model | 1/255 | 2/255 | 4/255 | 8/255 | 10 → 200 steps, 5 restarts | Flags |
| --- | --- | --- | --- | --- | --- | --- |
| `rcnn` robust ResNet | **51 %** | **74 %** | **96 %** | 99 % | unchanged | none |
| `rvit` robust ViT | **46 %** | **78 %** | **94 %** | 99 % | unchanged | none |
| `ccnn` normal ResNet | 100 % | 100 % | 100 % | 100 % | – | none |
| `cvit` normal ViT | 100 % | 100 % | 100 % | 100 % | – | none |

- **The robustness is real (no masking flags) but weaker than on VISOB** (14 % and 17 % at 1/255): the UBIPr models are less confident (lower clean accuracy), so a smaller push flips them. The two robust models are again alike, so robustness again follows robust pre-training.

Transfer (`29`, PGD without defence, 90 images correct for all four models; rows: model the attack was made on):

| source → target | rcnn | ccnn | rvit | cvit |
| --- | --- | --- | --- | --- |
| **1/255** rcnn | *28 %* | 4 % | 11 % | 13 % |
| ccnn | 0 % | *100 %* | 0 % | 8 % |
| rvit | 6 % | 2 % | *39 %* | 13 % |
| cvit | 0 % | 1 % | 0 % | *100 %* |
| **8/255** rcnn | *99 %* | 82 % | 79 % | 86 % |
| ccnn | 6 % | *100 %* | 6 % | 40 % |
| rvit | 74 % | 72 % | *100 %* | 90 % |
| cvit | 4 % | 27 % | 4 % | *100 %* |

- **The VISOB pattern, stronger:** attacks made on robust models transfer (8/255: 72–90 %; VISOB 34–78 %), attacks made on normal models hardly reach the robust ones (≤ 5.6 % PGD, ≤ 10 % MIM at every budget), and robust-to-robust transfer is 74–84 % (VISOB 34–38 %).
- **JPEG alone** (non-adaptive) halves PGD self-success at 1/255 on `ccnn` (48 %) and barely changes the others (`cvit` 92 %, `rcnn` 26 %, `rvit` 40 %).

### 4.22 UBIPr: explanations under attack and defence (`22`, `23`, run u3, 27 Dec)

ASA (three hiding methods), DeepLIFT and Shapley Flow as in sections 4.15–4.16, with UBIPr's registered masks, on the same 35 images (13 persons) for all four models. Row checks passed in all four reports (efficiency gap ≤ 2.8e-14; Flow sums to ASA, gap ≤ 1.9e-5; verification rows; counts). **Statistics:** with 13 persons the smallest Wilcoxon p is 2.4e-4, and Holm over each table's tests puts the floor of p_Holm at 0.13: no UBIPr comparison can reach Holm significance, so the results below are read from the subject-cluster bootstrap CIs (directional evidence). PGD success on these images at 1/255: `rcnn` 6 %, `rvit` 23 % (the masking check's own images: 51 %, 46 %; the 35 here are those correct for all four models, the more confident ones), both normal models 100 %.

**Successful attacks turn every part against the true identity (normal models, PGD 1/255, share minus noise control):** `ccnn` iris −0.31 [−0.41, −0.20], sclera −0.11 [−0.14, −0.08], skin −1.41 [−1.51, −1.32] (blur); `cvit` iris −0.38, sclera −0.07, skin −1.45; the same signs, all CIs excluding zero, with mean and inpaint hiding. As on VISOB (section 4.15).

**Failed attacks on the robust models still move the parts a little (differs from VISOB):** `rcnn`, PGD 1/255, 33 failed: iris −0.059 [−0.120, −0.005], sclera −0.022 [−0.055, +0.012], skin −0.086 [−0.203, −0.011] (blur; mean: iris −0.064, sclera −0.044; inpaint: iris −0.029, skin −0.043, all CIs excluding zero). `rvit`, 27 failed: skin −0.068 [−0.126, −0.025] (blur; −0.067 mean, −0.044 inpaint), iris only under blur. On VISOB the robust ResNet's failed attacks left every part within ± 0.04 (CIs over zero). The UBIPr models' smaller margins (section 4.21) fit this: an attack that does not flip the label still erodes the evidence.

**Defences restore labels, not explanations (all four models; distance of the defended attribution from the defended clean one, minus noise + defence, share, blur, 1/255):**

| Model | PGD + JPEG | BPDA-PGD through JPEG |
| --- | --- | --- |
| `rcnn` | +0.245 [+0.131, +0.397] | +0.254 [+0.139, +0.408] |
| `rvit` | +0.247 [+0.169, +0.336] | +0.247 [+0.168, +0.336] |
| `ccnn` | +0.614 [+0.482, +0.786] | +1.364 [+1.282, +1.446] |
| `cvit` | +1.142 [+1.061, +1.232] | +1.367 [+1.294, +1.449] |

p_Holm 0.044 (`rcnn`, `rvit`) and 0.053–0.059 (normal models). Label restoration by JPEG among successful PGD at 1/255: `ccnn` 57 %, `cvit` 3 %, `rcnn` 1 of 2, `rvit` 4 of 8; BPDA-PGD through JPEG succeeds after the defence on 100 % (normal models) and 9–11 % (robust models) at 1/255.

**Faithfulness (deletion AUC, clean, blur, true class; lower = better; rank agreement with ASA in brackets):**

| Model | ASA | DeepLIFT | LayerCAM | Eigen-CAM | random order |
| --- | --- | --- | --- | --- | --- |
| `rcnn` | 0.224 | 0.272 (0.50) | **0.235** (0.75) | 0.253 (0.75) | 0.439 |
| `rvit` | 0.163 | 0.286 (0.50) | **0.225** (0.65) | 0.244 (0.50) | 0.369 |
| `ccnn` | 0.132 | **0.143** (1.00) | 0.172 (1.00) | 0.172 (1.00) | 0.516 |
| `cvit` | 0.110 | 0.233 (0.50) | 0.180 (0.50) | **0.168** (1.00) | 0.359 |

ASA is again the most faithful (same caveat: the curve uses its own game). **Differs from VISOB:** after ASA, LayerCAM (not DeepLIFT) is the most faithful on both robust models, and DeepLIFT is second only on `ccnn`; the VISOB statement "DeepLIFT is the most faithful after ASA on the robust models" does not replicate. With three effective parts, rank agreements take few values (0.5, 1.0) and are coarse.

**Three levels of one explanation (replicates):**
- DeepLIFT summation gap median 7e-7 (`rcnn`) and 2e-6 (`ccnn`): exact on the ResNets; 67 % (`rvit`) and 97 % (`cvit`) on the ViTs.
- Shapley Flow, clean, blur: the ViTs route 76 % (`rvit`) and 90 % (`cvit`) of the evidence through the class token (VISOB 80 %, 86 %); the ResNets through skin regions 54–74 %, iris 18–33 %, sclera 7–8 %.
- **Failed attacks on the robust ViT lower its class-token route while the region routes stay put:** PGD 1/255, 27 failed: class token −0.216 [−0.406, −0.070]; iris, sclera and skin routes within ± 0.02 (CIs over zero). Section 4.16's finding on VISOB holds on UBIPr. On `rcnn` (no class token) the routes do not change (CIs over zero), but the iris's local credit drops (−0.169 [−0.322, −0.038]).
- Successful attacks reverse the main route: `ccnn` skin route −1.51, `cvit` class token −1.82.
- Exact vs sampled Shapley (clean, blur): KernelSHAP on parts with half the coalitions is off by 39–50 % of mean |phi|, LIME by 75–79 %; as on VISOB.

### 4.23 AutoAttack on the five VISOB models (`37`, extra checks 2, 28 Dec)

The masking check's 100 images (1 per class, seed 2); success = the 8-bit adversarial image is misclassified; Wilson 95 % CIs.

| Model | Budget | PGD (20 steps) | AutoAttack [95 % CI] | Broken by AA, not PGD / by PGD, not AA | Robust accuracy under AA |
| --- | --- | --- | --- | --- | --- |
| `rcnn` robust ResNet | 1/255 | 14 % | 15 % [9, 23] | 1 / 0 | 85 % |
| | 2/255 | 44 % | 47 % [38, 57] | 4 / 1 | 53 % |
| | 4/255 | 86 % | **97 %** [92, 99] | 12 / 1 | 3 % |
| `rvit` robust ViT | 1/255 | 17 % | 17 % [11, 26] | 0 / 0 | 83 % |
| | 2/255 | 48 % | 50 % [40, 60] | 3 / 1 | 50 % |
| | 4/255 | 92 % | **97 %** [92, 99] | 5 / 0 | 3 % |
| `ccnn`, `cvit`, `attn` | 1, 2, 4/255 | 100 % | 100 % [96, 100] | 0 / 0 | 0 % |

- **PGD with the masking check reports the robustness correctly at 1 and 2 of 255:** AutoAttack adds at most 3 points, within the intervals. The robust models' headline (14–17 % fooled at one 8-bit level, section 4.13) stands.
- **At 4/255 AutoAttack finds more** (robust ResNet 86 → 97 %, robust ViT 92 → 97 %): there, quote AutoAttack. Neither robust model keeps more than 3 % robust accuracy at 4 of 255.
- **No sign of gradient masking:** APGD-CE finds almost every success (robust ResNet 14 / 46 / 96 of the 15 / 47 / 97; robust ViT 17 / 47 / 95 of 17 / 50 / 97), APGD-T adds 0–3 images per budget, and Square, which uses no gradients, adds none. This agrees with `24` (section 4.13).
- The PGD column repeats `24`'s numbers on the same images (robust ViT 4/255: 92 % here, 91 % in `24`, a different random start).

### 4.24 Part-restricted attacks and mask stability (`34`, `35`, extra checks 1, 27 Dec)

**Part-restricted attacks.** p2c's 62 probe images; median part areas: iris 12.2 %, sclera + caruncle 11.1 %, lid 12.1 %, skin 64.6 % of the image (brow in 3 images: not interpreted). Success rate of the attack on the part minus the same attack on its control (points, paired bootstrap 95 % CI):

| Model | Budget | iris | sclera | lid | skin |
| --- | --- | --- | --- | --- | --- |
| `rcnn` robust ResNet | 8/255 | **+27** [+16, +39] | **+23** [+13, +32] | **−11** [−20, −5] | −10 [−18, −3] |
| | 16/255 | **+60** [+47, +73] | **+45** [+32, +58] | **−41** [−54, −30] | −2 [−5, 0] |
| `rvit` robust ViT | 8/255 | **+44** [+32, +56] | **+29** [+19, +40] | **−15** [−25, −7] | −2 [−5, 0] |
| | 16/255 | **+35** [+23, +48] | **+35** [+24, +47] | −11 [−26, +2] | 0 |
| `ccnn` normal ResNet | 2/255 | **+47** [+34, +58] | **+31** [+18, +44] | **−34** [−46, −21] | 0 (both 100 %) |
| `attn` (phase 1) | 2/255 | **+40** [+27, +53] | **+26** [+13, +39] | **−23** [−34, −11] | 0 (both 100 %) |
| `cvit` normal ViT | 2/255 | +3 [0, +8] | +2 [0, +5] | −8 [−15, −2] | 0 (both 100 %) |

Success of the part attack alone (robust ResNet / robust ViT at 8/255): iris 31 % / 48 %, sclera 27 % / 39 %, lid 5 % / 10 %, skin 90 % / 97 %, whole image 100 % / 100 %.

- **The iris and sclera are weak spots beyond their size** on every model that is not saturated: the same number of pixels elsewhere fools the model far less often. On the robust models this appears at 8–16 of 255, on the normal ones already at 2 of 255. (`cvit` is at the ceiling: its controls already succeed on 95–97 % of images at 2/255.)
- **The lid is less vulnerable than its control** on every model, and this holds when only controls that fell on skin are kept (below): the lid is a strong part, not a part compared with an unlucky control.
- **Skin** (65 % of the image) is attacked less effectively than its shifted copy on the robust models (−10 and −26 points at 2/255 on `rcnn` and `rvit`), consistent with the shifted copy covering eye parts.
- **ASA registers the attack on the attacked part.** Change of the attacked part's ASA share, part attack minus control: on the normal models positive at every budget for iris, sclera and lid, CIs excluding zero (`ccnn` iris +0.43 to +0.68, `cvit` +0.31 to +0.45); on the robust models negative while most attacks fail (`rcnn` iris −0.04 [−0.06, −0.03] at 2/255 to −0.11 [−0.18, −0.03] at 8/255: the attacked part loses evidence before the decision flips) and positive once they succeed (32/255: `rcnn` iris +0.43, `rvit` +0.48).

**Where the controls landed (`38`, extra checks 2b).** Every control was rebuilt from the mask file and seed and matched 34's exactly. Mean share of each control on each part: iris controls 89 % skin, sclera 82 %, lid 85 % (the rest on other eye parts); skin controls only 47 % skin (a shifted copy of the skin covers the eye). A control counts as "on skin" when at most 10 % of it lies on other eye parts: 41 of 62 iris controls, 33 of 62 sclera, 40 of 61 lid. Part minus control with skin controls only (points [95 % CI]):

| Model | Budget | iris | sclera | lid |
| --- | --- | --- | --- | --- |
| `rcnn` | 8/255 | +32 [+17, +46] (n = 41) | +27 [+12, +42] (33) | −8 [−15, 0] (40) |
| | 16/255 | +71 [+56, +83] | +48 [+30, +64] | −30 [−45, −15] |
| `rvit` | 8/255 | +46 [+32, +61] | +36 [+21, +52] | −15 [−28, −5] |
| `ccnn` | 2/255 | +51 [+37, +66] | +24 [+6, +39] | −30 [−45, −15] |
| `attn` | 2/255 | +39 [+24, +56] | +21 [+3, +39] | −18 [−32, −2] |

- **Iris and sclera remain weak spots against skin-only controls:** the iris gaps are as large as or larger than with all controls, the sclera gaps smaller on the normal models but with every CI above zero. **The lid remains stronger than skin** (CIs below zero for `rcnn` at 16/255, `rvit`, `ccnn` and `attn`; `rcnn` at 8/255 touches zero; `cvit` is at the ceiling).
- The skin result above is explained: a shifted copy of the skin lies 53 % on eye parts, so it is the stronger attack.

**Mask stability.** ASA on `rcnn` and `rvit` rerun with one part's border moved 3 px out or in (area change 1.4 % of the image for the iris, 2.5–2.8 % for sclera and lid):

| | `rcnn` | `rvit` |
| --- | --- | --- |
| Clean: rank correlation of the part values, median per run | 0.80–1.00 (blur: 1.00 in every run) | 0.90–1.00 (blur: 1.00) |
| Clean: top part unchanged | 75–100 % of images | 78–100 % |
| Under PGD 1 and 4/255: per-image sign agreement of the shift, median over cells | 0.95 | 0.93 |
| Under PGD: median shift keeps its sign | 95 % of part × condition cells | 96 % |

- **ASA's part-level conclusions do not depend on a 3-pixel error in where a mask puts a part's border.** The least stable cases are iris and sclera borders under mean hiding (top part kept in 75–80 % of images); blur hiding, the main setting, keeps it in 82–100 %. Moving the brow's border changes nothing (the brow is absent from almost every image).

### 4.25 Fairness: skin tone on VISOB, gender on UBIPr (`36`, `39`, 27–28 Dec)

**Skin tone on VISOB cannot be measured from these images.** ITA over the skin pixels of 979 images of 297 subjects puts 177 subjects (60 %) in the darkest category ("dark", ITA < −30) and 88 (30 %) in "brown". The median ITA by device and light ranges from −61 (Samsung, daylight) to −6 (iPhone, dim light), and one subject's ITA varies by a median of 42 degrees across their device × light conditions, more than the width of most ITA categories. Phone exposure and white balance dominate the measurement, so no skin-tone result is reported for VISOB.

**Gender on UBIPr** (UBIPr's annotations; the closed-set test has 13 women, 390 images, and 31 men, 929 images):

| Model | Test accuracy, women / men | Difference [95 % CI] | `seen` EER, women / men | `unseen` EER, women / men | PGD 1/255, women / men |
| --- | --- | --- | --- | --- | --- |
| `rcnn` | 64.6 / 48.1 % | +16.5 [−7.4, +39.2] | 8.2 / 15.6 % | 11.5 / 19.0 % | 50 / 52 % |
| `ccnn` | 79.7 / 62.6 % | +17.1 [−0.4, +33.8] | 3.1 / 10.3 % | 8.2 / 15.0 % | 100 / 100 % |
| `rvit` | 53.3 / 42.1 % | +11.2 [−13.5, +35.5] | 16.9 / 18.1 % | 15.6 / 21.9 % | 47 / 46 % |
| `cvit` | 63.3 / 53.1 % | +10.3 [−10.6, +30.2] | 6.6 / 15.0 % | 12.1 / 20.0 % | 100 / 100 % |

- **Recognition is better for women in every comparison** (4 models × accuracy, seen and unseen EER), but every accuracy interval includes zero and most EER intervals overlap. The comparisons share the same 13 women, so the consistency across models is not independent evidence: it may reflect these women's images (lighting, glasses, distance) rather than gender.
- **Attack success does not differ by gender:** at 1 and 2 of 255 the rates are within about 3 points; of the 28 gender gaps in PGD success (4 models × 7 budgets), one interval excludes zero (`rvit` 4/255: +9 points [+1.5, +18]), about what chance gives.
- Reported as descriptive; the small groups are a limitation (section 6).

### 4.26 The Swin-B pair: weights and training (Swin notebook 1, 28 Dec)

Same data, split (17,114 / 5,365 / 22,407 images, 300 classes; class list identical to the other phase 2 models), recipe and evaluation as section 4.12; only the backbone differs.

| | `rswin` robust Swin-B | `cswin` normal Swin-B |
| --- | --- | --- |
| ImageNet weights | adversarially trained, l_inf 4/255 (ARES; ImageNet clean 76.16 %, AutoAttack 56.16 % per RobustBench) | standard (ImageNet-1k) |
| Weight parity (max / mean logit diff., 16 images; top-1 agreement) | 4.8e-6 / 2.9e-7; 100 % | 1.6e-5 / 4.3e-7; 100 % |
| Tensors loaded / ignored | 329 / 0 (87.8 M values) | 329 / 0 |
| Epochs run / best | 40 (cap) / 39 | 31 (early stop) / 26 |
| Test accuracy (22,407 images, ± 95 % CI) | 90.6 % ± 0.4 | 95.8 % ± 0.3 |
| P2 EER [95 % CI] | 2.75 % [2.29, 3.31] | 1.17 % [0.89, 1.51] |
| **P3 EER, 283 unseen subjects [95 % CI]** | 5.47 % [5.17, 5.79] | **4.26 %** [4.02, 4.52] |
| P3 TAR at FAR 1 % | 72.9 % | 80.5 % |
| P3 rank-1 | 58.5 % | 71.9 % |
| Training time (one T4) | 460 min (10.3 min / epoch) | 372 min (10.9 min / epoch) |

- **Robust pre-training costs clean accuracy on Swin too:** 5.2 points of test accuracy (ViT 3.6, ResNet 3.1), P2 EER +1.6 points, P3 EER +1.2 points.
- **The normal Swin is the second-best open-set model of the project** (P3 EER 4.26 %, TAR 80.5 %, after the normal ResNet's 3.99 % and 82.6 %). **The robust Swin is better on unseen subjects than the robust ViT** (P3 EER 5.47 % vs 6.14 %, TAR 72.9 % vs 71.3 %) and worse than the robust ResNet (4.79 %).
- **The robust Swin reached the 40-epoch cap** with validation loss still falling slowly (4.43 → 4.41 over the last two epochs) at the minimum learning rate (1e-6); longer training would change little.
- One seed per model. Robustness (masking check, transfer, AutoAttack) and explanations: Swin notebooks 2 and 3.

### 4.27 The Swin-B pair: robustness, transfer and explanations (Swin notebook 2, run p2s, 29–30 Dec)

**Robustness and the masking check (`24`, 100 images, 1 per class, seed 2).** PGD success on the robust Swin at budgets of 1 / 2 / 4 / 8 of 255: **13 %** [8, 21] / **46 %** [37, 56] / **86 %** [78, 91] / 100 %; 10 → 50 → 200 steps change nothing (1/255: 13 / 13 / 13 %; 4/255: 85 / 86 / 86 %), 5 random restarts find nothing more, success rises monotonically with the budget to 100 %, and no gradient is zero or non-finite (median zero share 0). **`masking_flags`: none.** The robust Swin is as robust as the robust ResNet (14 / 44 / 86 %) and slightly more than the robust ViT (17 / 48 / 91 %, section 4.13). The normal Swin was not put through `24` (section 5); in the transfer run every attack crafted on it fools it on 100 % of images from 1/255.

**Transfer (`29`, 150 images correct for all seven models, PGD 20 steps, 8/255, no defence).** Success rate, rows = model the attack was crafted on, columns = model attacked:

| crafted on ↓ / attacked → | `rvit` | `cvit` | `attn` | `rcnn` | `ccnn` | `rswin` | `cswin` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rvit` | 100 % | 83 % | 58 % | 41 % | 58 % | 52 % | 61 % |
| `rcnn` | 45 % | 67 % | 63 % | 100 % | 71 % | 29 % | 60 % |
| **`rswin`** | **75 %** | **72 %** | **47 %** | **49 %** | **49 %** | 99 % | **65 %** |
| `cvit` | 0 % | 100 % | 4 % | 1 % | 11 % | 0 % | 21 % |
| `attn` | 0 % | 15 % | 100 % | 1 % | 23 % | 0 % | 15 % |
| `ccnn` | 0 % | 15 % | 11 % | 1 % | 100 % | 0 % | 5 % |
| **`cswin`** | **0 %** | **23 %** | **4 %** | **1 %** | **15 %** | **0 %** | 100 % |

- **Attacks crafted on the robust Swin transfer to every model** (47–75 %), like those crafted on the robust ViT and ResNet; **attacks crafted on the normal Swin reach no robust model** (0–1 %) and at most 23 % of the normal ones.
- **The robust Swin is the hardest model to reach from outside:** 52 % from the robust ViT, 29 % from the robust ResNet, 0 % from every normal model.
- The pattern is the same with JPEG and with MIM (`summary_transfer_p2s.json`).

**Explanations (`22`, 42 images, 1 per class, correct for all seven models: p2c's probes; PGD, FGSM, BPDA-PGD at 1, 2, 4 of 255; JPEG 75 and 4-bit depth; blur / mean / inpaint hiding; DeepLIFT; Shapley Flow over Swin's 7 × 7 final grid).** Every row check passed in both reports (efficiency gap ≤ 3e-14; Flow sums to ASA within 8e-6). Attack success at 1 / 2 / 4 of 255: robust Swin PGD 12 / 31 / 79 %, FGSM 7 / 21 / 57 %, BPDA-PGD through JPEG 12 / 31 / 71 %; normal Swin PGD 100 / 100 / 100 %, FGSM 88 / 95 / 95 %, BPDA-PGD through JPEG 100 / 100 / 100 %, through bit depth 50 / 81 / 100 %.

- **Where the models look (clean images, share of the evidence, blur):** the robust Swin, like the other robust models, relies less on skin and more on the iris (skin 0.32, iris 0.24; robust ResNet 0.35 / 0.27, robust ViT 0.34 / 0.29) than the normal ones (normal Swin skin 0.55, iris 0.19; normal ResNet 0.62 / 0.15).
- **Failed attacks on the robust Swin leave the part attributions nearly unchanged:** no shift of a part's share (attack minus noise control) survives Holm correction for failed PGD or FGSM attacks at any budget (PGD 1/255, 37 images: iris −0.000 [−0.020, +0.019], sclera −0.017, lid −0.002). Skin loses a little share in the uncorrected intervals (−0.03 at PGD 1/255 to −0.13 at FGSM 4/255), so "unchanged" is approximate on Swin, as on UBIPr (section 4.22). Successful attacks move every part (PGD 4/255: iris −0.33 [−0.43, −0.23], skin −0.56).
- **Defences restore labels, not explanations, on both Swins.** Distance of the defended attribution from the defended clean one, minus the same distance for a noisy image (share, blur): robust Swin +0.13 to +0.68 under every attack and defence (Holm < 1e-9 in all 18 rows); there the defended attribution stays as far from the clean one as the undefended attack's (PGD 1/255 + JPEG: attack 0.154, defended 0.158, control 0.010). On the normal Swin JPEG restores the label after plain PGD at 1/255 on 93 % of fooled images (bit depth 64 %) and pulls the attribution part of the way back (attack 1.30, defended 0.24, control 0.07; difference +0.16 [+0.12, +0.21]), but **adaptive BPDA-PGD removes that effect** (it still fools the defended model on 100 % of images; defended distance 1.24, difference +1.17 [+1.12, +1.22]).
- **ASA is the most faithful explanation on both Swins** (deletion AUC, clean, blur; lower = more faithful): robust Swin ASA −0.01, DeepLIFT 0.20, LayerCAM 0.27, Eigen-CAM 0.33, random 0.47; normal Swin ASA 0.15, LayerCAM 0.19, Eigen-CAM 0.19, DeepLIFT 0.34, random 0.39.
- **DeepLIFT is not exact on Swin:** the median relative summation gap over all rows is 0.68 on the robust Swin and 1.12 on the normal Swin (ViTs 0.6–0.9, ResNets 0.00); on the normal Swin DeepLIFT is no more faithful than random in most conditions. Pixel-level DeepLIFT on Swin is qualitative only.
- **Shapley Flow:** Swin has no class token, so all evidence passes through the 7 × 7 regions; under successful attacks the flow through every eye region and skin falls (normal Swin PGD 1/255: skin −1.24, iris −0.26 of the score change); under failed attacks on the robust Swin no region's flow shift survives Holm.
- **Verification:** on the normal Swin every attack cuts the genuine-pair cosine score from 0.92 to 0.12–0.60 (all Holm < 1e-10) and leaves impostor scores unchanged (within 0.02).
- Small probe set: 42 images of 42 subjects, one seed.

---

## 5. Decisions and deviations

| Date | Decision | Reason |
| --- | --- | --- |
| 8 Oct | 10 training epochs instead of the paper's 100 | Shipped reference config; fits one Kaggle session |
| 13 Oct | Attacks and explanations on margin-free logits | The ArcFace margin needs the true label; inference never has it |
| 22 Oct | Test split pinned to the training run's list | A reshuffled split inflated accuracy (98.61 %) |
| 26–27 Oct | Budgets as exact 8-bit levels (1, 2, 4 of 255) | Real images are 8-bit; float ε = 0.001 is below one level |
| 31 Oct | C4 dropped; C2 reframed; C3 per condition | Re-check (section 2, phase 3) |
| 31 Oct | Cross-session and open-set protocols for new models | Random split leaks sessions |
| 18 Nov | Frames ≥ 1010 excluded | Synthetic frames in the Kaggle copy |
| 22 Nov | Epoch cap 40 for new models | Cross-session baseline needed 27 of 30 epochs |
| 30 Nov | Learned masks for training; 60 hand labels kept for validation | Hand labels exist for 60 images only |
| 30 Nov | Brow not interpreted | Present in 8–9 % of images; IoU 0.15 |
| 1 Dec | Robustness and restoration claims only under adaptive attack | BPDA and transform-robust PGD break both defences at every budget |
| 1 Dec | Region shifts reported per condition, with the area null and the noise control | The general claim holds in 7 of 12 conditions only |
| 2 Dec | ASA part findings reported only where they hold under all three hiding methods; brow not interpreted | Blur vs mean / inpaint rankings agree only moderately (Spearman 0.40); brow in 10 of 96 images |
| 1 Dec | Notebook 3 explains `attn_mask`, `attn`, `baseline`; `parts` and `attnet_gate` not trained | Time and GPU quota |
| 2 Dec | Defence model by adversarial fine-tuning of `attn` (`25`) | Supervisor asked for an architectural change or a defence model; notebook 3 showed no model is robust |
| 3 Dec | Adversarial training dropped after two runs; third recipe (batch norm frozen, 1e-5) not run | Run 1 no robustness, run 2 collapse; deadline 5 Dec; GPU better spent on the detector |
| 3 Dec | C4 revived as the defence contribution, built on ASA and tested against Feature Squeezing, PASA-style and adaptive attacks | It turns C3 (labels restored, explanations not) into a defence; uses notebook 3's data for a pilot at no GPU cost |
| 3 Dec | Main detector comparison with JPEG only; JPEG + bit kept for adaptive attacks | Bit-depth explanations noisy; their max with JPEG is weaker than JPEG alone |
| 3 Dec | Random tie-breaking at the 5 % false-alarm threshold | Feature Squeezing's score saturates at 2.0 for 6 % of benign probes of `baseline`; a strict threshold reported 0 % detection at 0 % false alarms |
| 15 Dec | Robust model from robust ImageNet pre-training (RobustBench) instead of our own adversarial training | Our adversarial training failed twice (section 4.10); published robust backbones remove that confound and are verified by parity |
| 15 Dec | Robust ViT-S + ConvStem (Singh, Croce & Hein, NeurIPS 2023) with DeiT-S as its normal twin | Small enough for a T4, same size class as the phase 1 models; a robust and a normal model of one architecture |
| 17 Dec | Commits by team members only, no AI attribution (AGENTS.md); code changes delivered as patches | Team rule |
| 18 Dec | DeepLIFT-Rescale as the gradient-path method (not Integrated Gradients) | One backward pass, exact on ReLU networks (summation-to-delta), comparable on ASA's game |
| 22 Dec | Shapley Flow computed exactly (closed form over the parts), not by sampling | Five parts make it exact at little cost; checked against the authors' brute force |
| 22 Dec | ASA, Shapley Flow and DeepLIFT presented as three levels of one explanation, not an ensemble or average | Averaging explanations is not new (Rieger & Hansen 2019; Bhatt et al., IJCAI 2020); the levels answer different questions and Flow sums to ASA |
| 23 Dec | A2LC not implemented | It flips class tags of SAM masks, while our errors are boundaries; out of scope for the time |
| 23 Dec | Blind labels drawn by one annotator; `30` reported as a negative result | Time; no explanation score beat the margin |
| 23 Dec | Robust ResNet-50 (Salman et al., NeurIPS 2020) and torchvision ResNet-50 added | Separates robust training from architecture (2 × 2) |
| 24 Dec | p2r explains the ResNets on p2c's probe images (`SAME_IMAGES_AS`), 48 of 62 | Comparable images across the five models; rvit / cvit / attn not rerun |
| 25 Dec | SAM dropped after the first comparison | SAM 2.1 gives no gain; SAM 3 fails on eye parts |
| 25 Dec | UBIPr kept in private Kaggle datasets; crops and masks only in `/tmp`, result zips numbers only; no dataset image in papers without care | CC BY-NC-SA 4.0 (non-commercial, share-alike); cite Padole & Proença, ICB 2012 |
| 26 Dec | UBIPr classes are persons (both eyes pooled), split cross-session with a held-out open set | Mirrors VISOB's cross-session and open-set protocols; both eyes of a person are one identity in VISOB too |
| 26 Dec | UBIPr models trained from ImageNet weights, not from the VISOB models | Same recipe as VISOB, so the two datasets compare like for like; VISOB initialisation kept as an option |
| 26 Dec | UBIPr's official masks registered onto our crops (`33`), not our segmentation model | The release cuts each eye at its own framing and resolution; the official masks are ground truth for that dataset, where our DeepLabV3 masks would be a zero-shot guess |
| 27 Dec | UBIPr explanations on 35 images, 3 per class; reported by CI, not by Holm | 44 test classes, of which 13 persons have images correct for all models with a mask; with 13 persons the Holm floor is 0.13 |
| 27 Dec | Part attacks compared with the same region shifted elsewhere, not only with the whole image | Separates "which part" from "how many pixels" |
| 27 Dec | Skin tone dropped as a fairness variable on VISOB; gender on UBIPr instead | ITA varies more with phone and light than between subjects (section 4.25); UBIPr annotates gender, one camera |
| 28 Dec | AutoAttack without FAB-T | Time; Square already gives the gradient-free check; APGD-CE and APGD-T found almost every success |
| 28 Dec | Swin-B chosen as the third architecture (over DINOv2 / v3) | A robust Swin exists (RobustBench `Liu2023Comprehensive_Swin-B`), DINOv2 has no robust version; ported with parity checks on branch `swin` |
| 29 Dec | Swin notebook 2: masking check on the robust Swin only | GPU quota (about 3 h per Swin-B model); a normal model fails at 1/255 and every earlier normal model had no flags; the normal Swin is 100 % fooled from 1/255 in the transfer run |
| 29 Dec | Swin-B attacked 4 images at a time (`SWIN_BATCH = 4`) in 22, 29, 34, 35, 37 | 16 ran out of T4 memory; batch size does not change any result, only the run time |
| 1 Jan | `37` resumable by stage, compiled network, Square at 32 images per batch (`SQUARE_BATCH`) | The first Swin run spent 11.3 h without finishing a budget; none of these changes alters the attacks (same seeds and settings; the compiled network gives the same successes as eager calls in the tests) |
| 28 Dec | Swin: stages 1–3 frozen, input resized 256 → 224 inside the model | Partial fine-tuning as for the ViTs and ResNets (the robust features are kept); the resize keeps every budget, mask and attack in the 256 × 256 image space of the other models |

---

## 6. Limitations and open issues

- **One training seed** per new model; differences between heads are "on this run".
- **Mask validation is an upper bound** (prefill anchoring); blind subset not separable without `sample.csv`.
- **Single-dataset** results; the UBIPr cross-dataset protocol is built but not run. (Superseded 27 Dec: UBIPr below.)
- **Data licence:** the Kaggle copy's licence fields conflict; the official route (signed VISOB Data Sharing Agreement through the supervisor) has not been taken. Needed before journal submission.
- **Privacy:** the repository could be cloned without credentials on 30 Nov and contains `src/generated_masks.zip` (masks derived from VISOB images); the checkpoint dataset and one notebook were public on 18 Nov. All must be private.
- **No robust model.** Adversarial training was tried twice without success (section 4.10); the only defence result is a detector, and it is not robust to adaptive attacks (section 4.11). An attack that also keeps the explanation still was not tested.
- **Detector on two models, one seed, one squeezer setting** (JPEG quality 75, 4-bit depth, 10-step attacks); the PASA-style baseline uses ASA in place of PASA's integrated gradients.
- 8 × 8 explanation maps are coarse (one cell ≈ 32 px); ASA uses pixel-level part hiding to compensate.
- **Phase 2 (25 Dec):**
    - One seed for each of the four phase 2 models; robust-vs-normal and CNN-vs-ViT differences are "on this run".
    - The robust ViT has 9 of 12 blocks frozen and the robust ResNet stages 1–3: robustness is that of the ImageNet features after partial fine-tuning; fully fine-tuned robust models were not trained.
    - AutoAttack not run; robustness rests on PGD with the masking check (steps, restarts, budget grid, gradient statistics) and on transfer. (Superseded 28 Dec: AutoAttack run, section 4.23; FAB-T not run.)
    - Blind labels: 36 images, one annotator; no inter-annotator agreement yet.
    - ASA on 48–62 images per model (images correct for all compared models); masking check on 100, transfer on 300.
    - DeepLIFT is not exact on the ViTs (60–90 % gap); pixel-level claims on ViTs rest on it only qualitatively.
    - Still single-dataset (UBIPr not run; superseded 27 Dec, below); the data licence and privacy items above still apply.
    - **The repository was readable without credentials on 25 Dec** (anonymous clone worked) and still contains `src/generated_masks.zip`; make it private again.
- **UBIPr (27 Dec):**
    - Only 88 of 254 persons have a second session: the closed-set test covers 44 persons and the open set 44; 164 trained classes are never tested.
    - Test accuracy 45–68 %; with the `alonso2025` pairing the best `unseen` EER is 11.6 %, short of the published 1.31 % on that pairing (different crops, single-session training classes, fewer persons): the UBIPr models replicate the findings but are not a competitive UBIPr system.
    - Official masks accepted for 48 % of the requested crops (28 % have no segmented eye image under the same name, 22 % fail the registration checks); the accepted ones fit to NCC 0.996 (median).
    - UBIPr's masks have no lid or caruncle class and the crop leaves the brow out: three effective ASA parts (iris, sclera, skin), so part-level comparisons with VISOB are on those three only.
    - ASA on 35 images of 13 persons per model: no comparison can reach Holm significance (floor 0.13); the explanation results are directional.
    - The zero-shot results (VISOB models on UBIPr, notebook 1) ran but are not recorded (download failed).
    - One seed; both ViTs stopped at the 40-epoch cap.
- **Extra checks (28 Dec):**
    - Part attacks on 62 images per model; brow in 3 images (not interpreted).
    - Mask stability on the two robust models only, ±3 px per part, one part at a time.
    - Fairness: gender on UBIPr only (13 women in the test), descriptive; skin tone not measurable on VISOB.
    - AutoAttack without FAB-T.
- **Swin (29–30 Dec):** one seed; the robust Swin stopped at the 40-epoch cap; stages 1–3 frozen (robustness is that of robust ImageNet features after partial fine-tuning); DeepLIFT is far from exact on Swin (median gap 0.68 robust, 1.12 normal); no masking check on the normal Swin; ASA on 42 images; the robust Swin's skin share moves slightly under failed attacks (uncorrected).

---

## 7. Provenance

| Result | Run | Code |
| --- | --- | --- |
| 97.96 % baseline | `baseline-run.ipynb`, 8–9 Oct | branch `nandini`, 7f19820 |
| C1 ablation, detection | Kaggle `ocular-adv-xai-end-to-end-run`, 25 Oct | 34b4db9 |
| C2 / C3 (heuristic masks) | Kaggle full run, 27 Oct | da52f8c |
| Masks, split, timing | notebook 1, 30 Nov | 97ce92b |
| Mask validation | notebook 1b, 30 Nov | 97ce92b |
| `attn_mask`, `attn` | notebook 2 (account A), 30 Nov – 1 Dec | ca7cae0 |
| C2, C3, adaptive attacks, P1 / P3 of the base model, dataset check | notebook 4 (account A), 1 Dec, `results.zip` | dab100e |
| `baseline`, `gap` | notebook 2 (account B), 1 Dec | ca7cae0 |
| Gradient-masking check, ASA | notebook 3 (account A), 1–2 Dec | 3f9c8cb |
| Adversarial fine-tuning, runs 1 and 2 | notebook 5 (account B), 2–3 Dec | 968967e + `25` carried in the notebook |
| Detector pilot | CPU, notebook 3's `rows_asa_*.csv`, 3 Dec | `pilot.py` |
| Detector | notebook 7 (account A), 3 Dec; analysis rerun on CPU from `probes_*.csv` | 968967e + `26`, `27` carried in the notebook |
| Robust / normal ViT weights, parity | phase 2 notebook 1, 16 Dec | 130ae97 |
| `rvit`, `cvit` trained and evaluated | phase 2 notebook 1, 16–17 Dec | 130ae97 |
| Masking check (ViTs), 3 × 3 transfer, ASA (p2), + DeepLIFT (p2b) | phase 2 notebook 2, 18–19 Dec | 417779e, d88d7aa, 8650542 |
| ASA + DeepLIFT + Shapley Flow on rvit, cvit, attn (p2c) | phase 2 notebook 2, 22–23 Dec | 21793a2 |
| Explanation-based warning | CPU, p2c's `rows_asa_p2c_rvit.csv` | 5949897 |
| Blind labels, DeepLabV3 / SAM 2.1 / SAM 3 comparison | `phase2-sam-masks.ipynb`, 23 Dec; labels in a private Kaggle dataset (`blind-labels`) | 04bd731 |
| Robust / normal ResNet-50 weights, parity, training | phase 2 notebook 1 ("ViT and CNN (phase 2 check)"), 23–24 Dec | 04bd731 |
| Masking check (ResNets), 5 × 5 transfer, ASA + DeepLIFT + Flow on ResNets (p2r) | phase 2 notebook 2, 24 Dec | 04bd731 |
| UBIPr zero-shot (not recorded) | UBIPr notebook 1 (`cross_dataset_ubipr.ipynb`), 25–26 Dec | `ubipr` branch, step 1 |
| UBIPr split, `p2u_*` trained and evaluated | UBIPr notebook 2 (`phase2-ubipr-training.ipynb`, Kaggle "ubipr-training"), 26 Dec, `results_ubipr_training.zip` | 7183715 |
| UBIPr `alonso2025` pairing for `p2u_*` | UBIPr notebook 2 again, 27–28 Dec, `results_ubipr_training.zip` (second version) | 463d12a |
| UBIPr segmentation release checks (structure, grey values, registration test) | CPU scratch notebook on Kaggle, 26 Dec (numbers only; not kept) | the checks are repeated in `33`'s QC |
| UBIPr masks, masking check, 4 × 4 transfer, ASA + DeepLIFT + Flow (u3) | UBIPr notebook 3 (`phase2-ubipr-robustness.ipynb`), 26–27 Dec, `results_ubipr_robustness.zip` | beac5d2 |
| Part-restricted attacks, mask stability, skin tone (p2x) | extra checks 1 (`phase2-extra-checks.ipynb`), 27 Dec, `results_extra_checks.zip` | baae615 |
| UBIPr results by gender (u4) | `phase2-ubipr-fairness.ipynb`, 28 Dec, `results_ubipr_fairness.zip` | 92e0023 |
| AutoAttack (p2x2) | extra checks 2 (`phase2-extra-checks-2.ipynb`), 27–28 Dec, `results_extra_checks_2.zip` | 4510c1a |
| Where the part attacks' controls landed (`38`) | extra checks 2b (`phase2-control-composition.ipynb`, CPU), 28 Dec, `results_control_composition.zip` | 92e0023 |
| Swin masking check, 7 × 7 transfer, ASA + DeepLIFT + Flow (p2s) | Swin notebook 2 (`phase2-swin-robustness.ipynb`), 29–30 Dec, `summary_masking_rswin.json`, `summary_transfer_p2s.json`, `matrix_transfer_p2s.csv`, `summary_asa_p2s_rswin.json`, `summary_asa_p2s_cswin.json`, `analysis_asa/p2s_rswin/`, `analysis_asa/p2s_cswin/`, `*_all_models.csv` | ab8c4e9 (24), d74c307 (22, 29) |
| Swin-B weights, training, 04, 15 | Swin notebook 1 (`phase2-swin-training.ipynb`), 28 Dec, `swin_*_swin.json`, `run_` / `results_` / `history_` / `summary_` / `verification_summary_p2_*_swin_swin_gap_s1.*`, `summary_training_p2.csv` | 76d398a |

Result files are kept in the Kaggle notebook outputs (private) and are not committed. The 27 Oct and 25 Oct outputs are also on Deepanshu's laptop (`D:\TempCLG\results`).

---

## 8. Next steps (from 25 Dec; updated 27 Dec)

Phase 1's list (to 5 Dec) is done or carried over below.

1. Merge `phase2` into `main` (pull request; CI must pass); make the repository private; remove `src/generated_masks.zip`.
2. **UBIPr** (second dataset; CC BY-NC-SA 4.0): **done 27–28 Dec** (sections 4.19–4.22, `alonso2025` pairing included). Still to add: the zero-shot numbers (notebook 1's `results.zip`). Optional: train from the VISOB models instead of ImageNet (one run of about 3 h), or with larger sclera-centred crops, to narrow the gap to published UBIPr results.
3. **Part-restricted attacks, control composition and mask stability: done 27–28 Dec** (section 4.24).
4. Second annotator on the 36 blind images (inter-annotator IoU): open. Border sensitivity of ASA: done (section 4.24).
5. **AutoAttack: done 28 Dec** (section 4.23). **Second seed:** `phase2-second-seed-training.ipynb` (the four phase 2 models with seed 2, about 2 sessions) and `phase2-second-seed-robustness.ipynb` (masking check and ASA next to seed 1, 1–2 sessions) are ready, not run.
6. **Swin:** trained (section 4.26); robustness, transfer and explanations done (section 4.27). Next: `phase2-swin-extra-checks.ipynb` (part attacks, mask stability, AutoAttack; about 15–20 GPU h), then merge `swin` into `main`.
7. Venue: journal (handoff plan: IEEE T-BIOM or Neurocomputing, submit 5–10 Apr 2027) or conference; decide with the supervisor.
8. Paper figures from existing files (no GPU): the 2 × 2 robustness table, the transfer heat-map, the three-level explanation figure.
