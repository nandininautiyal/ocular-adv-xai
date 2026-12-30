# Explaining attacks and defences in ocular recognition (ocular-adv-xai)

A B.Tech research project by Nandini Nautiyal, Deepanshu Sain and Aindrila Kundu, building on
ABRobOcular (Krishnamurthy and Rattani, 2025): what adversarial attacks and defences do to the
explanations of an ocular recognition model, and what anatomy-aware explanation adds.

## What this project found

Ocular (periocular) recognition models can be fooled by small adversarial perturbations, and
defences such as JPEG compression are usually judged only by whether the predicted identity comes
back. This project asks what attacks and defences do to the model's **explanation**: which eye parts
(iris, sclera, lid, skin) the decision rests on, before and after.

Main results (details, numbers and caveats in `research_record.md`):

1. **The base paper's benchmark is too optimistic.** Its released attack code under-reports success
   (BIM 74 % corrected vs 8 % released, MIM 71 % vs 30 %), and its random split leaks: 99.2 % of test
   images share a recording session with training images; the Kaggle VISOB copy holds synthetic frames.
2. **Attacks move the explanation, even when they fail.** Heatmaps move more than under same-budget
   noise in 42 of 42 conditions; the true-class evidence leaves the iris for the skin.
3. **Defences restore the label, not the explanation**, shown with heatmaps and with Shapley values;
   adaptive attacks (BPDA, transform-robust PGD) defeat both JPEG and bit-depth reduction.
4. **Validated eye-part masks** for VISOB (iris IoU 0.953, sclera 0.874 against 60 hand labels).
5. **Attention pooling halves the error on unseen people.** Replacing the paper's Flatten + Dense head
   (155 M parameters) with attention pooling (24 M) lowers the open-set EER from 12.6 % to 5.0 %.
   It does not make the model more robust.
6. **Anatomical Shapley Attribution (ASA)**, exact Shapley values over five eye parts, is the most
   faithful explanation tested, at the cost of sampling methods. It shows that attention trained to look
   at the eye is plausible but not faithful (less faithful than a random order).
7. **Defence side.** Adversarial fine-tuning gave no robust model within the compute available. An
   explanation-consistency detector (explain the input and its JPEG copy, flag disagreement) is the best
   of six detectors on the attention model (74 % of PGD attacks at 5 % false alarms, vs 55 % for Feature
   Squeezing), but like every detector tested it fails against attacks built to pass it.
8. **Phase 2: robustness comes from robust pre-training, not the architecture.** Robust and normal
   versions of a ResNet-50 and a ViT-S (robust ImageNet weights from RobustBench): the robust ones are
   fooled by PGD on 14-17 % of images at 1/255 with no gradient masking, the normal ones on 100 %.
   Attacks made on robust models transfer; attacks made on normal models do not. Defences restore labels,
   not explanations, on every model. ASA, Shapley Flow and DeepLIFT are used as three levels of one
   explanation (which parts, how their evidence reaches the score, pixel detail).
9. **A second dataset, UBIPr** (DSLR, visible light, 4-8 m): the four phase 2 models retrained on it and
   explained with UBIPr's own segmentation masks. Robustness, transfer and "defences restore labels, not
   explanations" replicate; UBIPr is much harder across sessions (test accuracy 45-68 %) and robust
   pre-training costs more there. The UBIPr explanation results rest on 35 images of 13 persons per model
   (directional). On the published pairing of Alonso-Fernandez et al. 2025 the best model reaches 11.6 % EER
   on held-out persons (published state of the art: 1.31 %), so UBIPr is a replication testbed here, not a
   competitive UBIPr system.
10. **Extra checks.** AutoAttack confirms the PGD robustness numbers at 1-2/255 (robust ResNet 15 % vs
   14 %, robust ViT 17 % vs 17 %; 5-11 points more at 4/255; the gradient-free Square attack adds nothing).
   Attacks restricted to one eye part show the iris and sclera are weak spots beyond their size (robust
   ResNet at 8/255: +27 points over the same area elsewhere), the lid is not; both hold against controls that
   fell on skin only. ASA's part results survive a 3-pixel error in
   every mask border. On UBIPr, attack success does not differ by gender (descriptive: 13 women); skin tone
   cannot be measured from VISOB's phone images.
11. **A third architecture, Swin-B** (robust and normal; windowed hierarchical transformer): trained with the
   same recipe. Robust pre-training again costs clean accuracy (test 90.6 % vs 95.8 %); the normal Swin is the
   second-best model on unseen people (EER 4.26 %). The robust Swin is robust with no gradient masking (PGD 1/255:
   13 %, like the robust ResNet's 14 %); attacks crafted on it transfer to every model (47-75 % at 8/255), attacks
   crafted on the normal Swin reach no robust model; defences restore labels, not explanations; ASA is again the most
   faithful explanation, and DeepLIFT is far from exact on Swin.

All new models are trained and evaluated on a leak-free protocol: cross-session (train on enrollment,
test on verification images), synthetic frames left out, verification on 283 unseen subjects (EER,
TAR at a fixed FAR). On UBIPr the same idea: persons as classes, session 1 for training, session 2 for
testing, and a held-out set of persons for the open-set test. One training seed per model.

## Notebooks and what they produced

The study ran as Kaggle notebooks in `notebooks/kaggle/` (2 x T4, 12-hour sessions, resumable).
Section numbers refer to `research_record.md`.

| Notebook | What it does | Results |
|---|---|---|
| `prepare-masks-and-timing.ipynb` | cross-session split and open-set list; eye masks for all 44,886 split images; explanation pool; timing | 4.6 |
| `validate-masks.ipynb` | scores the learned masks against the 60 hand labels (CPU) | 4.7 |
| `train anatomy models attention run.ipynb` | trains and evaluates `attn` and `attn_mask` | 4.8 |
| `train anatomy models baseline run.ipynb` | trains and evaluates `baseline` (the paper's head) and `gap` | 4.8 |
| `paper-model-attacks-and-xai.ipynb` | base paper's model: corrected attacks, heatmaps, defences, adaptive attacks, verification, dataset audit | 4.1-4.5 |
| `explain-and-attack.ipynb` | gradient-masking check and ASA on `attn_mask`, `attn`, `baseline` | 4.9 |
| adversarial training (not yet committed) | adversarial fine-tuning of `attn` and `attn_mask` (script 25) | 4.10 |
| `explanation-detector.ipynb` | explanation-consistency detector vs Feature Squeezing, PASA-style and LayerCAM, with adaptive attacks | 4.11 |
| `baseline-run.ipynb` | training record of the base paper's model (October) | 4.1 |
| `cross_dataset_ubipr.ipynb` | UBIPr notebook 1: zero-shot UBIPr verification of the VISOB models (protocols `ours` and `alonso2025`); run, numbers not yet recorded | - |
| `phase2-vit-weights-and-training.ipynb` | phase 2: converts the robust and clean ViT-S and ResNet-50 (28), then trains `vit_cls` / `rn_gap` on each (03) and evaluates them (04, 15); smoke run first | phase 2 |
| `phase2-sam-masks.ipynb` | phase 2: SAM 2.1 (prompted from DeepLabV3) and SAM 3 (text prompts) eye masks (31), scored with 18 next to the DeepLabV3 masks against the blind hand labels, one comparison table | phase 2 |
| `phase2-robustness-and-explanations.ipynb` | phase 2: gradient-masking check (24) on both ViTs, transfer matrix (29) over robust ViT, clean ViT, `attn` and the robust / clean ResNet-50 (run `p2r`), ASA (22, 23) on all five, with DeepLIFT (`22 --deeplift`, `src/xai/deeplift.py`) scored on the same game and Shapley Flow (`22 --flow`, `src/xai/shapley_flow.py`; 23's `flow_shift.csv`) | phase 2 |
| `phase2-ubipr-training.ipynb` | UBIPr notebook 2: UBIPr crops (20) and the person-level cross-session split (32), then the four phase 2 models trained on UBIPr (03) and evaluated (04, 15 `seen` / `unseen`, optionally the `alonso2025` pairing) | 4.20 |
| `phase2-ubipr-robustness.ipynb` | UBIPr notebook 3: UBIPr's official masks registered onto the crops (33), gradient-masking check (24), 4 x 4 transfer (29), ASA + DeepLIFT + Shapley Flow (22, 23) on the UBIPr models | 4.19, 4.21, 4.22 |
| `phase2-extra-checks.ipynb` | extra checks 1: part-restricted attacks (34) on the five VISOB models, mask stability (35) on the robust ones, skin tone (36) | 4.24, 4.25 |
| `phase2-extra-checks-2.ipynb` | extra checks 2: AutoAttack (37) on the five VISOB models (and 38, if extra checks 1's output is attached) | 4.23 |
| `phase2-control-composition.ipynb` | extra checks 2b (CPU): where the part attacks' controls landed (38), part vs control on skin-only controls | 4.24 |
| `phase2-ubipr-fairness.ipynb` | UBIPr results by gender: verification (15 x1 subsets), accuracy and PGD success (39) | 4.25 |
| `phase2-swin-training.ipynb` | Swin notebook 1: converts the robust and normal Swin-B (28, parity), trains `swin_gap` on each (03), evaluates (04, 15) | 4.26 |
| `phase2-swin-robustness.ipynb` | Swin notebook 2: masking check (24) on the robust Swin, 7 x 7 transfer (29), ASA + DeepLIFT + Shapley Flow (22, 23) on both | 4.27 |
| `phase2-swin-extra-checks.ipynb` | Swin notebook 3: part attacks (34), mask stability (35), AutoAttack (37) on the Swins | running |
| `phase2-second-seed-training.ipynb`, `phase2-second-seed-robustness.ipynb` | the four phase 2 models trained again with seed 2, then masking check and ASA next to seed 1; not yet run | - |

## Repository structure

ocular-adv-xai/
- third_party/ABRobOcular/   vendored reference code, see Acknowledgements (never modified)
  - AB_Rob_Ocular/            core attack/defense library
  - Detection and Attribution/  ABRobOcular's own multi-detector (has its OWN
    config.yml/train.py/eval.py/predict.py, separate from the top-level ones)
  - Black-Box Defense/         Patch/Strip augmentation notebooks
  - train.py / eval.py / predict.py / dataset_loader.py   base recognition model scripts
  - config.yml
  - fgsm_sample_run.py
  - ORIGINAL_README.md         original repo's README, untouched
  - VENDORED_FROM.txt          provenance: commit hash, date, notes
- src/models/    wrapper around the reference model (Xception+ArcFace) and margin-free logits; anatomy-guided
  heads on the same backbone (anatomy_model.py: attention pooling with an eye-mask loss, a parts head whose
  score splits exactly over the eye parts, an AttNet-style gate) and their mask-supervised trainer
- src/data/      training data with eye masks: 03's augmentation applied to the image and its mask (masked_generator.py)
- src/attacks/   FGSM/BIM/PGD/MIM/CW, Patch Occlusion, Monocle Blending; the 8-bit budget
  helper (budget.py); adaptive attacks through the defences (adaptive.py); the ablation of
  the vendored attacks' flaws (ablation.py); the gradient-masking statistics and the attention-scaled
  attack aas_pgd (masking.py)
- src/defences/  JPEG and bit-depth reduction (inference time, with parameters); Strip and Patch
  Augmentation (training time). EAT and the unified defense are training-time too.
- src/xai/       LayerCAM + Eigen-CAM; heuristic eye masks (masks.py); learned eye masks (seg_masks.py);
  Anatomical Shapley Attribution, exact Shapley values over eye-part groups (shapley.py); KernelSHAP and
  LIME on the same parts and on patches, and the agreement of attribution maps (part_baselines.py)
- src/compare/   heatmap divergence metrics; region mass, area, enrichment and entropy per eye region
- src/detect/    heatmap-consistency detection from October (superseded by scripts 26 and 27)
- src/analysis/  statistics (subject-cluster bootstrap, Wilcoxon, Holm, permutation tests) and
  the area-baseline null
- src/eval/      verification and identification metrics (EER, TAR at FAR, rank-1, CIs)
- src/generated_masks.zip   legacy: 150 preliminary heuristic masks made before the PR #24 mask
  rewrite; no code uses it
- scripts/       00-33, see below
- notebooks/     kaggle/: the Kaggle notebooks run for the study (table above); baseline-run.ipynb
  (training record of the base paper's model); cross_dataset_ubipr.ipynb (zero-shot UBIPr)
- docs/          mask_labelling.md (hand-labelling eye masks with local tools)
- splits/        visob_test.csv, the pinned test list of the checkpoint
- tests/         pytest suite (CPU, tiny ArcFace model)
- configs/       experiment configs
- data/          gitignored
- requirements.txt
- research_record.md   research log: every run, result, decision and limitation
- README.md

### Scripts

| Script | What it does | Runs on |
|---|---|---|
| 00_sanity_check.py | first plumbing check of the vendored model on the small HuggingFace ABRobOcular_Attacks subset (not VISOB) | any |
| 01_build_manifest.py | one row per VISOB image (relpath, subject, device, lighting, eye, phase, frame index), parsed from the paths | Kaggle |
| 02_make_splits.py | splits and symlink tree: `random` (paper protocol, test pinned to splits/visob_test.csv), `cross_session` (train on enrollment, test on verification images), `open_set` (subjects outside the 300 classes) | Kaggle |
| 03_train_baseline.py | trains Xception + ArcFace; writes `class_index_<tag>.json` next to the checkpoint | Kaggle GPU |
| 04_eval_clean.py | clean accuracy (overall, per device, lighting, eye, phase) and the list of correctly classified images | Kaggle GPU |
| 05_run_experiment.py | the main experiment: attacks, defences, controls, heatmaps, region masses, every map saved | Kaggle GPU |
| 06_attack_smoke.py | vendored attacks at eps = 0.001 (paper replication only) | Kaggle GPU |
| 07_check_patch_positions.py | renders the paper's Fig. 7 patch positions | any |
| 08_check_attacks.py | attack success against epsilon on the real checkpoint | Kaggle GPU |
| 09_heatmap_demo.py | clean, attacked and defended heatmaps of a few images | Kaggle GPU |
| 10_check_masks.py | QC overlays of the heuristic masks | Kaggle |
| 11_run_detection.py | heatmap-consistency detection from October (superseded by 26 and 27) | Kaggle GPU |
| 12_analyse.py | statistics, tables, figures, report.md and report_v2.md from the CSVs of 05 and 11 | laptop |
| 13_attack_ablation.py | vendored to standard attacks, fixing one flaw at a time | Kaggle GPU |
| 14_adaptive_attacks.py | non-adaptive PGD vs BPDA-PGD vs transform-robust PGD through JPEG and bit depth (optionally aas_pgd) | Kaggle GPU |
| 15_eval_verification.py | verification and identification: P1 (random split, reproduction only), P2 (cross-session, training subjects), P3 (open-set, unseen subjects), x1 (zero-shot on UBIPr; `--x1-protocol ours` or `alonso2025`, the pairing of Alonso-Fernandez et al. 2025 with our crops) | Kaggle GPU |
| 16_check_dataset.py | checks of the Kaggle VISOB copy (counts, synthetic frames, test-train overlap) and per-image heuristic mask areas | Kaggle CPU |
| 17_make_eye_masks.py | learned eye masks (periorbital DeepLabV3, zero-shot) in model-input geometry | Kaggle GPU |
| 18_validate_masks.py | exports a labelling pack; scores eye masks against hand labels (IoU, Dice) | Kaggle or laptop |
| 20_prepare_ubipr.py | UBIPr crops (VISOB-like, from the annotated eye corners) and their manifest, for zero-shot verification (15 x1) and for training (32), with the pair counts of both x1 protocols | Kaggle |
| 21_make_train_masks.py | 64 x 64 training masks for every image (or converted from 17's file) and how often each eye part is in the crop | Kaggle GPU |
| 22_anatomical_shapley.py | Anatomical Shapley Attribution of clean, noisy, attacked and defended images, next to CAM and attention part masses, the parts model's exact receipt and KernelSHAP / LIME baselines; optionally verification pairs; run times and map agreement | Kaggle GPU |
| 23_analyse_asa.py | statistics, tables, figures and report_asa.md from the rows of 22 | laptop |
| 24_gradient_masking.py | gradient-masking check: PGD success against steps and budget, pgd vs aas_pgd vs random restarts, gradient and attention statistics, masking_flags | Kaggle GPU |
| 25_adversarial_finetune.py | adversarial fine-tuning of a trained model (FGSM with random start or PGD-K, margin loss; optionally every layer, batch norm frozen; for attn_mask the mask loss on the adversarial image); best epoch by PGD accuracy on a validation subset, resumable | Kaggle GPU |
| 26_explanation_detector.py | explanation-consistency detection as deployed: for clean, noisy and attacked images (PGD, aas_pgd, BPDA through JPEG or bit depth, transform-robust PGD through both), the label, softmax, ASA and LayerCAM part shares of the input and of its JPEG, bit-depth and Gaussian-noise copies, for the predicted class only | Kaggle GPU |
| 27_analyse_detector.py | detection tables from the rows of 26: label change, Feature Squeezing, PASA-style noise sensitivity, LayerCAM and ASA consistency; AUROC with subject-bootstrap intervals and detection rate at 5 % false alarms (held-out subjects, random tie-breaking) | laptop |
| 28_convert_vit_weights.py | phase 2: downloads the robust ViT-S + ConvStem (RobustBench Singh2023) and the clean DeiT-S (timm), and the robust ResNet-50 (RobustBench Salman2020Do_R50) and the clean one (torchvision), converts them to the tf-keras models of `src/models/vit.py` / `src/models/resnet.py` and checks logit parity with the originals (must print PARITY PASSED) | Kaggle CPU |
| 29_transfer_attacks.py | phase 2: PGD and MIM crafted on each model and shown to every model (images correct for all of them), with and without JPEG; source x target matrix of success rates, white-box on the diagonal | Kaggle GPU |
| 30_explanation_warning.py | phase 2: can the probe's own three-level explanation (ASA, Shapley Flow, DeepLIFT; 22's rows) flag an attack, including failed ones? AUROC of probe-only scores against the model's margin | CPU |
| 31_sam_masks.py | phase 2: eye-part masks from SAM 2.1 (box + clicks from the learned mask) or SAM 3 (text prompts) in mask-file format for 18; `--compare` puts several 18 results in one table with paired differences | Kaggle GPU |
| 32_ubipr_splits.py | UBIPr: person-level cross-session split of 20's crops (class-folder tree of links for 03 / 04, a held-out open set, the `seen` / `unseen` lists for 15 x1) | Kaggle |
| 33_ubipr_masks.py | UBIPr: the official segmentation masks (`ubipr1.tar`, "Single Eyes Segmented") registered onto 20's crops (eye corners, then ECC; accepted on pixel correlation and the annotated iris), written as a mask file for 22 | Kaggle CPU |
| 34_part_attacks.py | PGD restricted to one eye part, against the same region shifted elsewhere and the whole image; ASA on every attacked image | Kaggle GPU |
| 35_mask_stability.py | compares 22 runs with one part's mask border moved in or out against the unshifted run | CPU |
| 36_skin_tone.py | Individual Typology Angle of every image's skin pixels, per image and per subject | Kaggle CPU |
| 37_autoattack.py | AutoAttack-style evaluation (APGD-CE, APGD-T, Square; `src/attacks/autoattack.py`) next to PGD on the same images | Kaggle GPU |
| 38_control_composition.py | rebuilds 34's controls from the masks and seed, records which parts each covered, and redoes part vs control on controls that fell on skin | CPU |
| 39_ubipr_fairness.py | UBIPr results by gender: test accuracy, PGD success, verification EER, person-cluster bootstrap | CPU |

Each script's docstring gives its smoke-run and full-run commands.

## Setup

Python 3.11 or newer (requirements.txt pins the versions used for the tests and the analysis):

git clone https://github.com/nandininautiyal/ocular-adv-xai.git
cd ocular-adv-xai
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

PyTorch and torchvision are needed only to make the eye masks (17); Kaggle has them preinstalled.

## How to run

- **Tests (laptop, CPU, no data):** set `TF_USE_LEGACY_KERAS=1`, then run `python -m pytest tests -q`.
  The suite uses a tiny ArcFace model and synthetic images.
- **Experiments (Kaggle):** the notebooks in `notebooks/kaggle/`, each in a private Kaggle notebook with GPU
  T4 x2, Internet on and the secret `github_token`; the first cell of each lists its inputs. They guard
  Kaggle's 12-hour limit and resume when the previous version's output is attached. A robustness difference
  between models counts only if 24 reports no masking flag for each of them.
- **Single scripts:** the order is 01 -> 02 -> 04 (correct-image list) -> 05 / 14 / 15 / 16 / 17. Every
  TensorFlow script runs in its own process (`!python ...`); never import TensorFlow in a notebook cell.
  Start every long run with a 2-3 minute smoke run.
- **Analysis (laptop, no model):** each GPU script writes rows CSVs that a CPU script turns into tables
  and figures: 05 -> 12 (`python scripts/12_analyse.py --experiment-rows rows_<tag>.csv --out-dir analysis_<tag>`;
  add `--areas` with 16's per-image area CSV for runs whose rows have no area columns), 22 -> 23 (ASA),
  26 -> 27 (detector; `--probes probes_<model>.csv` reruns the analysis from an earlier run's output).
- **Eye-mask validation:** label the exported images with a local tool and score them with
  `scripts/18_validate_masks.py`; see docs/mask_labelling.md.

## Data

Datasets, trained model weights and results are not committed to this repo (`.keras` / `.h5`
files are gitignored; the checkpoint is 1.7 GB). The pipeline uses VISOB and, since 25 Dec 2026, UBIPr.

- VISOB: the Kaggle copy `mubashirulhassan00/visob-augmented-recent` (v1, 134,258 crops of
  240 x 160 pixels, which the loaders stretch to 256 x 256). It is a third-party upload whose
  licence fields conflict; the official route is a signed VISOB Data Sharing Agreement, to be
  requested through the supervisor. `scripts/01_build_manifest.py` documents the expected layout.
  Never redistribute the images.
- UBIPr (Padole and Proenca, "Periocular Recognition: Analysis of Performance Degradation Factors",
  ICB 2012): the Original release (`ubipr.tar`) and the segmentation release (`ubipr1.tar`, "Single Eyes
  Segmented"), each as a private Kaggle dataset. Licence CC BY-NC-SA 4.0 (non-commercial, share-alike,
  cite the paper). The notebooks keep the crops and masks in `/tmp`; never download, share or publish them,
  and show no UBIPr image in a paper without care.
- Checkpoint `Xception_ArcFace_full.keras`: a Kaggle Dataset of Nandini's, meant to be private
  (it was still public on 18 Nov 2026; the owner is to make it private);
  ask her to share it with your Kaggle account.

## Where results live

Results, checkpoints and images are never committed to this repository and never put on a public page.
Every number in `research_record.md` comes from the files below.

**Final runs (30 Nov - 3 Dec 2026):** Nandini's laptop, `C:\Users\nauti\Desktop\BTP\results\`,
one folder per notebook, each holding that notebook's Kaggle Output (checkpoints left on Kaggle):

| Folder | Notebook | Key files |
|---|---|---|
| `01_prepare_masks/` | prepare-masks-and-timing | `splits/`, `eye_masks/mask_qc_*.png`, `mask_summary_*.json` |
| `01b_validate_masks/` | validate-masks | `mask_validation/`, `eye_masks/mask_qc_hand60.png` |
| `02_attention_models/` | train anatomy models attention run | `logs/03_*.log`, `eval_clean/`, `verification/` |
| `02_baseline_gap_models/` | train anatomy models baseline run | `logs/03_*.log`, `eval_clean/`, `verification/` |
| `03_explain_and_attack/` | explain-and-attack | `asa/rows_asa_*.csv`, `analysis_asa/<model>/` (report_asa.md, figures), `masking/` |
| `04_paper_model/` | paper-model-attacks-and-xai | `results.zip` (rows, analysis_v2 figures, adaptive attacks, verification, dataset check) |
| `05_adversarial_training/` | adversarial training | `summary_adversarial_training.csv`, `trained_models/log_*.csv`, `run_*.json` |
| `07_detector/` | explanation-detector | `detector/rows_det_*.csv`, `analysis_detector/` (`report_detector.md`, `detection.csv`, `tpr_differences.csv` after the tie-breaking rerun) |

Trained checkpoints (`.keras`) stay in the Kaggle notebook outputs of accounts A and B, shared between
the team's accounts only.

**Phase 2 and UBIPr runs (16-27 Dec 2026):** the private Kaggle notebook outputs, and the result zips
downloaded from them (numbers only, no images or masks): phase 2 notebooks 1-2 and the SAM notebook;
UBIPr notebook 2 `results_ubipr_training.zip` and notebook 3 `results_ubipr_robustness.zip`; extra checks
`results_extra_checks.zip`, `results_extra_checks_2.zip`, `results_control_composition.zip` and
`results_ubipr_fairness.zip` (27-28 Dec).

**Earlier runs (October, superseded except the attack ablation):** Deepanshu's laptop,
`D:\TempCLG\results`: the 27 Oct run (rows, summaries, image list, examples), its analyses
(`analysis_full/`, `analysis_v2/`) and a copy of Nandini's 25 Oct run (`nandini_oct25/`).

## Contribution workflow

- main is the stable branch, no direct commits.
- Each team member works on their own personal branch: deepanshu, aindrila, nandini.
- Merge into main via Pull Request; at least one other teammate reviews before merging.
- Keep commits scoped and messages descriptive.
- Nothing is published to the web: Kaggle notebooks and datasets stay private.

## Acknowledgements

Portions of this codebase are adapted from ABRobOcular (Krishnamurthy and Rattani, 2025).
The source repository displays an Apache-2.0 license badge; no separate LICENSE file
was present in the source repo at the time of vendoring. Source:
https://github.com/Bharath-K3/ABRobOcular

Krishnamurthy, B., and Rattani, A. (2025). ABRobOcular: Adversarial benchmarking and
robustness analysis of datasets and tools for ocular-based user recognition.
Neurocomputing, 130352.