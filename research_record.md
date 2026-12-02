# Research record: adversarial attacks, defences and explanations in ocular recognition

Last updated: 2 Dec 2026. Base paper: Krishnamurthy & Rattani, *ABRobOcular: Adversarial Benchmarking and Robustness Analysis of Datasets and Tools for Ocular-Based User Recognition* (preprint, SSRN 5123794; code `github.com/Bharath-K3/ABRobOcular`, commit 7d117b7). Dataset: Kaggle copy of VISOB (`mubashirulhassan00/visob-augmented-recent`, 134,258 images). BTP evaluation: 10–11 Dec 2026; results to be wrapped up by 5 Dec, paper written after.

**Where we stand.** On the base paper's model, everything is run: the corrected attacks (C1) reach 100 % success with PGD, BIM and CW at 1/255; attacks move explanations off the iris even when they fail to flip the label (C2, with validated masks); JPEG and bit-depth defences fall to adaptive attacks at every budget, and a restored label does not bring back the explanation (C3). For the extension asked for by the supervisor: validated eye masks (done), two attention models under a leak-free cross-session protocol (done), the base paper's head and plain pooling under the same protocol (done: the base paper's head has twice the open-set error of any pooling head; learned attention is best, and mask supervision costs part of its gain), part-level Shapley explanations under attack (done: the most faithful attribution in every model; attacks turn iris and sclera against the true identity; the mask-supervised attention map looks anatomical but does not reflect what drives the decision).

---

## 1. Research question and contributions

**Question.** When an ocular recognition model (Xception + ArcFace, as in the base paper) is attacked, which eye parts does its evidence move away from and towards, do defences restore that evidence and not only the label, and does guiding the model's attention to the eye anatomy change this?

| # | Contribution | Status (1 Dec) | Evidence |
| --- | --- | --- | --- |
| C1 | Corrected re-benchmark of the base paper's white-box attacks | **Holds** | 300-image ablation, 25 Oct (section 4.2) |
| C2 | Explanation shift under attack, with validated masks and controls | **Holds, per condition**: attacks move maps more than noise in 42 of 42 groups, including failed attacks; successful attacks take iris mass from the true-class map | Notebook 4, 1 Dec (section 4.3) |
| C3 | Do defences restore explanations | **Holds, reframed**: label restoration does not restore the explanation; both defences fall to adaptive attacks at every budget | Notebook 4, 1 Dec (sections 4.3, 4.4) |
| C4 | Training-free attack detection from explanation consistency | **Dropped** 31 Oct | Explanations add nothing over prediction alone (AUROC 0.927 vs 0.925); already published for generic images |
| E1 | Validated anatomical eye masks for VISOB | **Done** | 60 hand labels, section 4.7 |
| E2 | Anatomy-guided attention (mask-supervised attention, masks needed only in training) | **Done** (1 seed): pooling heads halve the base paper's open-set EER at 1/6.5 of its size; learned attention is best; mask supervision costs part of that gain | Section 4.8 |
| E3 | Anatomical Shapley Attribution (ASA): exact Shapley values over eye-part groups, under attack and defence, with matched noise controls | **Done**: most faithful attribution in every model; shows attacks turn the eye parts against the true identity; shows the mask-supervised attention is plausible but not faithful | Notebook 3, 2 Dec (section 4.9) |

Related work to position against: AttNet (Zhao & Kumar, TIFS 2018: fixed gain inside the eye region, masks needed at test time), Doh et al. 2024 (KernelSHAP over face regions), Chakraborty et al., CVPR-W 2022 (heatmap shift under attack in face recognition), SAD (arXiv 2020, explanation restoration), Ye et al., IJIS 2021 (explanation-based detection).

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

**Caveat:** most labels were corrected from the model's prefill; a few were drawn from scratch. Without the pack's `sample.csv` the two cannot be separated, so these figures are an upper bound on the model's accuracy.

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

---

## 6. Limitations and open issues

- **One training seed** per new model; differences between heads are "on this run".
- **Mask validation is an upper bound** (prefill anchoring); blind subset not separable without `sample.csv`.
- **Single-dataset** results; the UBIPr cross-dataset protocol is built but not run.
- **Data licence:** the Kaggle copy's licence fields conflict; the official route (signed VISOB Data Sharing Agreement through the supervisor) has not been taken. Needed before journal submission.
- **Privacy:** the repository could be cloned without credentials on 30 Nov and contains `src/generated_masks.zip` (masks derived from VISOB images); the checkpoint dataset and one notebook were public on 18 Nov. All must be private.
- 8 × 8 explanation maps are coarse (one cell ≈ 32 px); ASA uses pixel-level part hiding to compensate.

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

Result files are kept in the Kaggle notebook outputs (private) and are not committed. The 27 Oct and 25 Oct outputs are also on Deepanshu's laptop (`D:\TempCLG\results`).

---

## 8. Next steps (to 5 Dec)

Every planned experiment has run.

1. Optional, 20 min of GPU: base paper's model P3 with `--max-frame 1009`, for a like-for-like comparison with section 4.8.
2. Collect all outputs (`results.zip` of notebook 4; the Output folders of notebooks 1–3) in one private results folder.
3. Write one sentence per claim for the paper, from sections 4.2–4.9.
4. Repo: commit notebooks 1–4 and this record, delete `src/generated_masks.zip` and the Phase 0 files, update AGENTS.md, make the repository private.
