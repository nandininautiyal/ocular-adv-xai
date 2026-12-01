# Research record: adversarial attacks, defences and explanations in ocular recognition

Last updated: 1 Dec 2026. Base paper: Krishnamurthy & Rattani, *ABRobOcular: Adversarial Benchmarking and Robustness Analysis of Datasets and Tools for Ocular-Based User Recognition* (preprint, SSRN 5123794; code `github.com/Bharath-K3/ABRobOcular`, commit 7d117b7). Dataset: Kaggle copy of VISOB (`mubashirulhassan00/visob-augmented-recent`, 134,258 images). BTP evaluation: 10–11 Dec 2026; results to be wrapped up by 5 Dec, paper written after.

**Where we stand.** The corrected re-benchmark of the base paper's attacks (C1) holds. The explanation-shift study (C2) and the defence-restoration study (C3) are being re-run with validated eye masks and adaptive attacks (notebook 4, running). The extension asked for by the supervisor (novelty in the model, the masks and the explanation method) is built and partly run: validated eye masks (done), two attention models trained under a leak-free cross-session protocol (done), baseline and plain-pooling models (training), part-level Shapley explanations under attack (notebook 3, next).

---

## 1. Research question and contributions

**Question.** When an ocular recognition model (Xception + ArcFace, as in the base paper) is attacked, which eye parts does its evidence move away from and towards, do defences restore that evidence and not only the label, and does guiding the model's attention to the eye anatomy change this?

| # | Contribution | Status (1 Dec) | Evidence |
| --- | --- | --- | --- |
| C1 | Corrected re-benchmark of the base paper's white-box attacks | **Holds** | 300-image ablation, 25 Oct (section 4.2) |
| C2 | Explanation shift under attack, with controls | **Reframed** on 31 Oct; re-run with learned masks running (notebook 4) | 27 Oct run (section 4.3) |
| C3 | Do defences restore explanations, judged per condition and under adaptive attack | Re-run running (notebook 4) | 27 Oct run; adaptive attacks pending |
| C4 | Training-free attack detection from explanation consistency | **Dropped** 31 Oct | Explanations add nothing over prediction alone (AUROC 0.927 vs 0.925); already published for generic images |
| E1 | Validated anatomical eye masks for VISOB | **Done** | 60 hand labels, section 4.6 |
| E2 | Anatomy-guided attention (mask-supervised attention, masks needed only in training) | **Trained** (1 seed); comparison models training | Section 4.7 |
| E3 | Anatomical Shapley Attribution (ASA): exact Shapley values over eye-part groups, under attack and defence, with matched noise controls | Built and tested on synthetic data; VISOB run next (notebook 3) | — |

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

- **30 Nov, notebook 1** (account A, `main` 97ce92b): cross-session split and open-set list built; training masks for all 44,886 split images (60 from hand labels, 44,826 segmented by the periorbital model in 82 min); 1,200-image explanation pool (4 verification images per class); timing run. Results in sections 4.5 and 4.6.
- **30 Nov, notebook 1b** (CPU session): **eye masks validated** against the 60 hand labels. Section 4.6.
- **30 Nov – 1 Dec, notebook 2** (account A, `main` ca7cae0): **`attn_mask` and `attn` trained** (40 epochs each, 380 and 370 min, one per T4) and evaluated. Section 4.7.
- **1 Dec, notebook 2** (account B): `baseline` + `gap` under the same recipe. A first attempt failed after 18 min (an older notebook copy required masks); restarted. **Running.**
- **1 Dec, notebook 4** (formerly `next_run`, account A): base paper's model under attack and defence with learned masks, adaptive attacks, verification. **Running.**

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

Test accuracy **97.96 %** (13,585 of 13,868), margin-free logits. Because of the leakage found on 31 Oct, this number reproduces the base paper but does not measure generalisation to new sessions.

### 4.2 C1: the released attack code under-reports attack success

On the same model and the same 300 images at the paper's setting (ε = 0.001, float), corrected implementations give:

| Attack | Released code | Corrected |
| --- | --- | --- |
| BIM | 8 % | **74 %** |
| MIM | 30 % | **71 %** |

Causes: BIM, MIM and PGD skip the ε-ball projection or apply it only at the end; softmax is applied twice; the released "CW" is sign steps plus noise. This explains why the paper's BIM success rates (0.68–4.43 %) are implausibly low.

### 4.3 C2 and C3 on the base paper's model (27 Oct run, heuristic masks)

- All 24 white-box conditions move heatmaps more than same-budget random noise.
- "Attention moves from the eye to the periocular skin" **does not hold as stated**: drift towards each region's area share explains 61–83 % of the shift.
- **What holds:** after a successful attack, the true-class map loses its eye-centred structure while the adversarial-class map stays on the eye (FGSM 4/255, LayerCAM, mass outside the ellipse: +0.163 vs +0.006; failed attacks −0.045).
- Restoration (C3): the pooled gap "restored 0.84 vs not restored 0.68" is mostly the mix of attacks (+0.049 within attack × budget × defence conditions); the 0.98 noise reference had no defence applied. To be judged per condition and under adaptive attack.
- CW: 8-bit rounding undid 37.5 % of the CW successes in this run (confidence margin added since).
- Detection (C4, dropped): prediction alone AUROC 0.925; prediction + explanation 0.927; explanation alone 0.872; Feature Squeezing 0.887.

**Caveat found 30 Nov:** the heuristic masks used here agree poorly with hand labels (sclera IoU 0.17, section 4.6). Part-level statements from this run are superseded by notebook 4.

### 4.4 Data findings

- Random split: 98.2 % of test images share subject, device, lighting, eye and session with training images.
- Synthetic frames: frames numbered 1010+ (43,716 enrollment and 1,350 verification images left out of the cross-session split).
- One unreadable image: `iphone_day_light_short/verification_right_eye/3320/3320_1003_r_c.png` (open set), skipped by `15`.

### 4.5 Eye-part coverage (cross-session split, learned masks)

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

### 4.6 E1: the learned eye masks agree with hand labels (60 images, 60 subjects)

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

### 4.7 E2: anatomy-guided attention (cross-session, seed 1)

| | `attn_mask` (mask-supervised attention) | `attn` (same head, no mask loss) |
| --- | --- | --- |
| Epochs run / best epoch | 40 / 37 | 40 / 40 |
| Test accuracy (22,407 verification images) | 97.10 % ± 0.22 | 97.09 % ± 0.22 |
| P2 EER, training subjects | 1.25 % [0.93, 1.62] | 1.09 % [0.77, 1.47] |
| P2 TAR at FAR 1 % | 98.7 % | 98.9 % |
| **P3 EER, 283 unseen subjects** | **5.94 % [5.60, 6.28]** | **5.00 % [4.72, 5.32]** |
| P3 TAR at FAR 1 % | 74.7 % [73.0, 76.4] | 77.1 % [75.4, 78.6] |
| P3 rank-1 | 66.1 % | 67.1 % |
| Training time (one T4) | 380 min | 370 min |

- The mask loss (KL between the attention map and the eye region) fell from 0.22 to 0.045 in training and from 0.12 to 0.048 on validation: the attention is anchored on the eye without overfitting.
- On training subjects, mask supervision costs nothing. On unseen subjects it costs about 0.9 points of EER (non-overlapping confidence intervals). Hypothesis for notebook 3: constraining attention to the eye discards periocular skin context that helps separate new identities.
- Both models reached the 40-epoch cap; validation loss had plateaued (`attn`: −0.01 over its last 10 epochs at the minimum learning rate).
- Confidence intervals are over test images, not over training runs: one seed per model.

### 4.8 Pending

| Run | Gives | Status |
| --- | --- | --- |
| Notebook 2, account B: `baseline`, `gap` | the base paper's head and plain pooling under the same recipe; completes table 4.7 | running |
| Notebook 4: base paper's model, learned masks, adaptive attacks, verification | C2 and C3 with validated masks; restoration under adaptive attack | running |
| Notebook 3: gradient-masking check (`24`) and ASA (`22`, `23`) on `attn_mask`, `attn`, `baseline` | E3; where each model looks part by part; how attacks and defences move it; which robustness numbers are valid | after both notebook 2 runs |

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

Result files are kept in the Kaggle notebook outputs (private) and are not committed. The 27 Oct and 25 Oct outputs are also on Deepanshu's laptop (`D:\TempCLG\results`).

---

## 8. Next steps (to 5 Dec)

1. Finish account B's `baseline` + `gap`; add its row to table 4.7.
2. Finish notebook 4; replace section 4.3's part-level results with the learned-mask results; add adaptive-attack restoration.
3. Run notebook 3 (account B, sharing account A's notebooks 1 and 2); add section 4.9 (gradient-masking verdicts, ASA per model).
4. Collect all outputs in one private results folder; one sentence per claim for the paper.
5. Repo: commit notebooks 2–4, delete `src/generated_masks.zip` and the Phase 0 files, update AGENTS.md, make the repository private.