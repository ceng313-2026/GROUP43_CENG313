# GROUP43_CENG313: ECG image digitization

CENG313 (Introduction to Data Science) course project on the Kaggle competition
[PhysioNet – Digitization of ECG Images](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
(Oct 2025 – Jan 2026, closed, but late submissions are still scored).

**Task:** given a picture of a printed 12-lead ECG (clean render, scan, phone photo, photo of a screen,
stained or damaged paper), recover the 12 voltage curves in mV.

## Group

**Group ID: 43**

| Name | Student ID | GitHub |
|---|---|---|
| Mehmet Emircan Küllücek | 24118080060 | @mmilesmorales |
| Aleksei Khlopkov | 23118080404 | @13cide |

## Data

- 977 training records. Each has a ground-truth CSV (12 leads, 10 s, sampled at 250–1025 Hz)
  and 9 images of the same ECG (types `0001` … `0012`, `0001` is the clean render).
  The hidden test set (about 1000 images) is only available inside a Kaggle notebook.
- For local work, records are split 90/10 **by record** (seed 0), so all images of one ECG stay
  on one side.
- The full data are 85.75 GB. We use a subset (about 2.5 GB) with the validation records:
  ground truth for 98 records and all 9 images for the first 30. Local scores use those 30 records
  (270 images).

**Getting the data.** The notebooks download our subset automatically into `data/` (from the
team's Google Drive, with `gdown`). The full data can be downloaded from the
[competition data page](https://www.kaggle.com/competitions/physionet-ecg-image-digitization/data)
after accepting the competition rules. `data/` is never committed.

## Assignment 1: EDA and baseline

Notebook: [`assignment1_eda_baseline.ipynb`](assignment1_eda_baseline.ipynb)

1. **Problem definition:** task, target (one mV sequence per lead) and the official SNR metric.
2. **Data overview:** shapes, types, missing values and duplicates of all files.
3. **EDA:** sampling rates and row counts, the signals and their energy per lead, Einthoven's law,
   the nine image types, how the metric reacts to errors, and a check of the clean-page template.
4. **Preprocessing:** no imputation (the empty cells are page layout), outliers kept, trace mask
   and scale from the grid, resampling. Each decision measured with the metric.
5. **Baselines:** all zeros, and a classical computer-vision digitizer (no learning).
6. **Kaggle submission:** late-submission scores and why they differ from the local ones.
7. **Conclusion:** key findings and next steps.

### Results — local validation & Kaggle late submissions

Late submissions (not on the leaderboard because the competition is closed). Score screenshot:
[`submissions/submissions.png`](submissions/submissions.png).

| Method | Local validation, 30 records (dB) | Kaggle private (dB) | Kaggle public (dB) |
|---|---|---|---|
| All zeros | 0.262 | 0.106 | 0.094 |
| Classical CV, all 9 image types | 1.023 | -4.311 | -4.073 |
| Classical CV, clean `0001` images only | 8.26 | – | – |
| *Reference, not ours:* public pretrained pipeline by hengck23 ([Kaggle notebook](https://www.kaggle.com/code/hengck23/demo-submission)) | *17.989* | – | – |

The classical baseline works on clean renders but is worse than zeros on most scans and photos,
because those pages are shifted, rotated or warped relative to the template. Its local average is
carried by the few clean pages, which is why it drops below zero on the hidden test. For scale:
the competition winners reached about 23 dB on the private test set.

## Assignment 2: proposed solution

Notebook: [`assignment2_solution.ipynb`](assignment2_solution.ipynb)

Our own three-stage pipeline (all code in `src/`, no Kaggle notebook code):

1. **Rectify** (`src/rectify.py`, no learning): SIFT + MAGSAC homography onto the shared page layout,
   then a coarse-to-fine local correction measured on the red grid (our own NumPy phase correlation).
2. **Segment** (`src/labels.py`, `src/dataset_build.py`, `src/seg_model.py`, `src/seg_train.py`):
   a U-Net (ResNet-34 encoder) that marks the trace of each printed row. It is trained on 7,840
   training images whose pixel labels were made automatically: each scan or photo is registered
   onto its own clean page and the ground truth is drawn at its template position. The final model
   is trained on sparse labels: at most 2 pixels per column, weighted by the sub-pixel height of the
   true signal (idea adapted from the 2nd place solution). At test time it runs with 3-shift
   test-time augmentation (`predict_page(..., shift=...)`).
3. **Read and post-process** (`src/template_reader.py`, `src/postprocess.py`): in each column of a
   lead's cell, reads the sub-pixel trace height around the U-Net logit peak ('colcentroid' decode)
   with **Viterbi peak tracking** across the top 3 peaks per column to reject spikes from text or
   neighbouring rows, then converts px to mV and s with the paper scale. The 3 shifted TTA readings
   are averaged at the signal level (`average_signals`, idea adapted from the 3rd place solution),
   and the first 2.5 s of the 10 s lead-II rhythm strip are fused with the short lead-II cell at
   1.35 : 1 weight (`fuse_lead_ii`, idea adapted from the 1st–3rd place solutions).

### Results — Assignment 2

| Method | Local validation, 30 records, scans + photos (dB) | Kaggle private (dB) | Kaggle public (dB) |
|---|---|---|---|
| A1 classical CV (baseline) | -2.33 | -4.311 | -4.073 |
| rectify + classical reader | 6.70 | 5.642 | 5.409 |
| rectify + U-Net (model 1) + reader | 9.90 | 8.634 | 8.414 |
| rectify + U-Net (model 2) + reader | 10.32 | 9.183 | 8.916 |
| rectify + U-Net (model 2) + 'ridge' reader | 13.04 | 11.891 | 11.634 |
| rectify + U-Net (model 2) + 'centreline' reader | 13.64 | 12.309 | 12.004 |
| rectify + U-Net (model 2, fine-tuned) + 'centreline' reader | 13.83 | 12.367 | 12.042 |
| rectify + U-Net (model 3, sparse column labels) + 'colcentroid' reader (v10) | 18.38 | 15.569 | 15.341 |
| + Viterbi peak tracking (0.02) + lead II fusion (1.35:1) | 18.69 | – | – |
| **+ 3-shift TTA with signal averaging, final (v13)** | **18.80** | **15.738** | **15.494** |

Model 1 was trained on a dataset with badly aligned labels, model 2 on the corrected dataset
(notebook section 3). The 'ridge' reader takes, in each column, the row where the U-Net is most
confident. 'centreline' also reads steep QRS flanks row by row. Model 3 is trained on sparse
column labels (at most 2 pixels per column, encoding the sub-pixel signal height) and read with
'colcentroid' (v10). On top of model 3, Viterbi tracking in `colcentroid`, lead II fusion
(`fuse_lead_ii`), and 3-shift TTA with signal averaging (`average_signals`) add +0.41 dB locally
(18.39 → 18.80 dB on the same logit cache; 19.64 dB on all 270 images) and +0.17 dB on the Kaggle
private test set (v13). The limb-lead projection (`project_limb_leads` in `src/postprocess.py`)
helps locally but lowered the leaderboard score twice, so it stays off. Details, per image type
and every intermediate submission: notebook sections 5, 7 and 8.

## How to run

The repository is public, so no account or token is needed. The data are downloaded
automatically by the first cell of each notebook (our ~2.5 GB subset, from the team's Google Drive)
into `data/`. This takes a few minutes the first time and is skipped afterwards.

**Option 1: Google Colab (easiest, no GPU needed)**
1. Open [Assignment 1 in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP43_CENG313/blob/main/assignment1_eda_baseline.ipynb).
2. Runtime → Run all. The first cell clones this repo and downloads the data.

The whole notebook runs in a few minutes. The classical CV baseline (section 5.2) is the slowest cell.

[Assignment 2 in Colab](https://colab.research.google.com/github/ceng313-2026/GROUP43_CENG313/blob/main/assignment2_solution.ipynb)
works the same way. It reads the saved evaluation results from `experiments/` and recomputes the
illustrations on a few images. The full evaluations, the dataset build and the training ran in Kaggle
kernels (hours of GPU time). The evaluation scripts are in `experiments/`, and the final
submission notebook is `kaggle/final_submission_v13.ipynb`. The trained weights
(`trace_unet.pt`, 98 MB) are the output of our Kaggle training kernel and are not in the repository.
Without them the notebook skips the live U-Net demo cell.

**Option 2: locally (Python 3.10 or newer)**
```
git clone https://github.com/ceng313-2026/GROUP43_CENG313.git
cd GROUP43_CENG313
pip install -r requirements.txt
jupyter notebook assignment1_eda_baseline.ipynb
```
Start Jupyter from the repo root (the notebooks import code from `src/`), then run all cells.
If the automatic download fails, download the
[data subset zip](https://drive.google.com/file/d/15VNuF-QR-IiCfIl4lqVwbvO-lLehtckv/view)
manually and unzip it into `data/`, so that `data/train.csv` exists.

**Just reading:** the notebooks are committed with all outputs, so they can be read on GitHub
without running anything. If GitHub cannot display one, use
[nbviewer](https://nbviewer.org/github/ceng313-2026/GROUP43_CENG313/blob/main/assignment1_eda_baseline.ipynb).

## Kaggle submission history

| Date | Kernel | Submission | Public (dB) | Private (dB) |
|---|---|---|---|---|
| 2026-11-11 | `physionet-late-submission-zeros` | all-zeros baseline | 0.094 | 0.106 |
| 2026-11-11 | `physionet-cv-submission` | classical CV baseline | -4.073 | -4.311 |
| 2026-12-05 | `group43-stage1-rectify-reader` v1 | A2: rectify + classical reader | 5.409 | 5.642 |
| 2026-12-06 | `group43-stage1-rectify-reader` v2 | + wider band + limb-lead projection | 5.297 | 5.542 |
| 2026-12-06 | `group43-stage1-rectify-reader` v2b | ablation: projection only | 5.235 | 5.525 |
| 2026-12-09 | `group43-stage2-unet-hybrid` v1 | A2: + trace U-Net (model 1), threshold 0.5 | 6.267 | 6.575 |
| 2026-12-09 | `group43-stage2-unet-hybrid` v2 | threshold 0.95 + extent decode | 6.814 | 7.122 |
| 2026-12-09 | `group43-stage2-unet-hybrid` v3 | own NumPy phase correlation (fixes the local correction on Kaggle) | 8.414 | 8.634 |
| 2026-12-09 | `group43-stage2-unet-hybrid` v4 | U-Net retrained on corrected data (model 2) | 8.916 | 9.183 |
| 2026-12-10 | `group43-stage2-unet-hybrid` v5 | 'ridge' decode on the logits, every image via the model | 11.634 | 11.891 |
| 2026-12-10 | `group43-stage2-unet-hybrid` v7 | 'centreline' decode + limb-lead projection incl. rhythm strip | 10.999 | 11.172 |
| 2026-12-10 | `group43-stage2-unet-hybrid` v8 | 'centreline' decode alone | 12.004 | 12.309 |
| 2026-12-10 | `group43-stage2-unet-hybrid` v9 | v8 with the U-Net fine-tuned 5.5 h more (`group43-train-unet-ft`) | 12.042 | 12.367 |
| 2026-12-14 | `group43-stage2-unet-hybrid` v10 | U-Net retrained on sparse column labels (`group43-train-unet-sparse`, idea adapted from the 2nd place solution) + 'colcentroid' decode | 15.341 | 15.569 |
| 2026-12-20 | `group43-v13-track-fuse-tta` v1 | v10 + Viterbi peak tracking in 'colcentroid' (0.02) + lead II fusion (1.35:1) + 3-shift TTA with signal averaging | **15.494** | **15.738** |

Screenshots: [`submissions/submissions.png`](submissions/submissions.png) (Assignment 1),
[`submissions/submissions_a2.png`](submissions/submissions_a2.png) (Assignment 2, v1–v10),
[`submissions/final_submission.png`](submissions/final_submission.png) (Assignment 2, final v13).

## Progress log

| Date | Contributor | Work |
|---|---|---|
| 2026-10-24 | Emircan | project scaffold, Kaggle API setup, competition research, official metric vendored into `src/` |
| 2026-10-25 | Emircan | EDA: dataset structure, nine image variants, paper layout and calibration verified against ground truth. SNR harness validated. All-zeros and classical-CV baselines implemented |
| 2026-11-02 | Emircan | results consolidated. Community pretrained pipeline (hengck23) run as external reference on the same validation cohort (17.989 dB) |
| 2026-11-07/11 | Emircan | dataset subset packaged (2.5 GB) and published on Drive for reproducible notebook runs. Kaggle late submissions tested, accepted and completed for both baselines (scores in the table above). Score screenshot added to `submissions/` |
| 2026-11-09–10 | Aleksei | `requirements.txt`, shared dataset downloader, `src/layout.py`, notebook restructure with per-plot interpretations, README rewrite |
| 2026-11-12 | Aleksei | repository transferred into the course organization `ceng313-2026`. Course-structure alignment (`__init__.py`, `models.py`, `submission_frame`). Notebook sections numbered per the course template. Kaggle scores merged into the README results |
| 2026-12-03 | Emircan | Assignment 2 plan. Feasibility of free pixel labels (registration of each scan onto its own clean page) and of test-time rectification, measured on the validation records |
| 2026-12-05/06 | Emircan | `src/rectify.py` (SIFT homography + grid-based local correction), `src/template_reader.py`. Stage-1 Kaggle kernel and late submissions (5.64 dB private) |
| 2026-12-06/08 | Emircan | `src/labels.py`, `src/dataset_build.py` (training set built in a Kaggle CPU kernel), `src/seg_model.py`, `src/seg_train.py`, `src/seg_eval.py`. U-Net trained on a Kaggle GPU kernel |
| 2026-12-09 | Emircan | hybrid stage-2 submission and decode/threshold sweep. Found that OpenCV's `phaseCorrelate` behaves differently on Kaggle and replaced it with our own NumPy phase correlation. Training set rebuilt (7,840 images) and U-Net retrained (9.18 dB private) |
| 2026-12-10 | Emircan | decode/threshold sweep for the retrained model on cached logits. New 'ridge' decode (11.89 dB private). `assignment2_solution.ipynb` report, README |
| 2026-12-10 | Emircan | error analysis (QRS flanks). 'centreline' decode (12.31 dB private). Projection tested on the leaderboard and dropped. Fine-tuning run of the U-Net (12.37 dB private) |
| 2026-12-13/14 | Emircan | label-ceiling measurements. Sparse column labels (`render_sparse`) and 'colcentroid' decode. U-Net retrained on them (15.57 dB private) |
| 2026-12-19/20 | Aleksei | merged branch onto the U-Net pipeline. Added Viterbi peak tracking in `colcentroid`, lead II fusion (`fuse_lead_ii`), and 3-shift test-time augmentation with signal averaging (`predict_page`, `average_signals`). Local scans+photos 18.39 → 18.80 dB; Kaggle submission `group43-v13-track-fuse-tta` v1 (15.74 dB private) |
| 2026-12-27 | Aleksei | merged upgrades to `main`; updated final Kaggle notebook (`final_submission_v13.ipynb`), submission screenshot, Assignment 2 report notebook, and README |

## Repository layout

```
├── README.md
├── requirements.txt
├── .gitignore                       excludes data/
├── assignment1_eda_baseline.ipynb   Assignment 1: EDA and baseline
├── assignment2_solution.ipynb       Assignment 2: our solution (rectify + U-Net + reader)
├── src/
│   ├── __init__.py
│   ├── data.py         dataset download, record-level split, ground-truth loading
│   ├── models.py       the two baselines and their evaluation with the metric
│   ├── utils.py        resampling, Einthoven residuals, Kaggle submission table
│   ├── metric.py       official competition metric (vendored) + per-record helpers
│   ├── layout.py       clean-page template and the ink hit-rate check
│   ├── baseline_cv.py  classical CV digitizer used by models.py
│   ├── rectify.py      A2 stage 1: homography + grid-based local correction onto the page layout
│   ├── labels.py       A2: automatic pixel labels (ground truth drawn on registered training images)
│   ├── dataset_build.py  A2: builds the training set (run in a Kaggle CPU kernel)
│   ├── seg_model.py    A2 stage 2: trace U-Net (timm ResNet-34 encoder), whole-page inference
│   ├── seg_train.py    A2: training loop, augmentation, loss (run in a Kaggle GPU kernel)
│   ├── seg_eval.py     A2: validation of the full pipeline with the official metric
│   ├── template_reader.py  A2 stage 3: trace tracking and px -> mV/s decoding
│   └── postprocess.py  A2: lead II fusion, TTA signal averaging, and limb-lead projection (projection off in final pipeline)
├── experiments/        A2 evaluation scripts and their result CSVs (stage1/, stage2/, pseudo_labels/)
├── kaggle/             A2: final_submission_v13.ipynb, the notebook of our best Kaggle submission
│                       (its code cells are copies of src/, weights are not committed)
└── submissions/        Kaggle score screenshots
```
