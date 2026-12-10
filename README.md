# EMPATHY Term Project — Comparing Multimodal LLMs on Emotion and Intensity Recognition in Philippine Political Street Interviews

**Course:** EMPATHY (AY 2026–2027, Term 1)  
**Group:** Group 6  
**Team Members:**
- Atienza, Lorenzo
- Divinagracia, Karl
- Lazaro, Charlemagne (Hayden)
- Paguila, Ryan
- Rivera, Dustine

---

## 1. Project Overview

This repository contains the experimental pipeline, annotation data, model outputs, evaluation scripts, and visualization code for our Empathic Computing study comparing **three general-purpose Multimodal Large Language Models (MLLMs)** on emotion recognition and intensity analysis in **unscripted Philippine political street interviews (vox-pop clips)**.

### Research Focus
General-purpose MLLMs are increasingly used for affective computing, yet little is known about how well they handle noisy, unscripted Filipino/Taglish speech and local cultural display rules—such as *ngiting-alangan* (nervous or polite smiling during criticism), *hiya*, and *pakikisama*. Our study investigates:
1. How accurately general-purpose MLLMs classify fine-grained emotions and intensity levels in Filipino political vox-pop clips.
2. Whether combining text, audio, and video yields positive cross-modal fusion gain over transcripts alone.
3. How models compare on reasoning groundedness (hallucination rate) and inference efficiency (latency).

### Experimental Design
- **Models Evaluated:**
  1. **Gemini (`4 Neon (Deeper analysis), thinking Low`)** — manual batched web runs (`manual_results/gemini.csv`)
  2. **Qwen (`Qwen2.5-Omni-7B`, NF4 4-bit quantized, greedy)** — Kaggle 2× T4 GPU runs (`manual_results/qwen.csv`)
  3. **MLLM 3** — *pending final model selection and run*
- **Five Input Modalities per Clip:**
  - `T` — Transcript only (`.txt`)
  - `TA` — Transcript + Audio (`.mp3`/`.wav`)
  - `TV` — Transcript + Muted Video (`.mp4`, audio stripped)
  - `AV` — Original Video with Audio (no transcript)
  - `TAV` — Full Multimodal (Transcript + Audio + Video)
- **Emotion Taxonomy (Plutchik's 32-Label Wheel):**
  - **24 Petal Labels** (8 emotion families × 3 intensity levels: `1 = Mild`, `2 = Moderate`, `3 = Intense`)
  - **8 Compound Dyads** (*optimism*, *love*, *submission*, *awe*, *disapproval*, *remorse*, *contempt*, *aggressiveness*; adjacent petal pairs with no intensity level)
- **Five Comparative Criteria:**
  1. **Discrete Classification Performance:** Exact Match Accuracy, Petal/Group Match Accuracy (with dyad overlap), and Macro F1-Score.
  2. **Fine-Grained Intensity Sensitivity:** Average Intensity Gap (`|Pred_Level - GT_Level|`) on matched non-dyad petal predictions, plus Level 1/2/3 distribution.
  3. **Cross-Modal Fusion Gain (Modality Ablation):** Petal/Group Accuracy across `T`, `TA`, `TV`, `AV`, and `TAV`, measuring `TAV − T`.
  4. **Cross-Modal Groundedness (Hallucination Rate):** Manual binary (`1/0`) audit of fabricated visual, vocal, or textual cues on `TAV` explanations.
  5. **Inference Efficiency:** Average latency per clip (`seconds/clip`) across modes.

---

## 2. Dataset Access (Google Drive)

To avoid committing large media files to GitHub, the curated raw video segments, extracted audio tracks, muted videos, and Taglish transcripts are hosted on Google Drive:

> **Dataset Google Drive Link:** [Philippine Political Street Interviews Dataset (Google Drive)](https://drive.google.com/drive/folders/15etDEGq4qe82iCFQ5iD6VJh8tERzXat3)

### Dataset Summary
- **Source:** 10 publicly available Philippine political street-interview / vox-pop videos (5 Facebook, 5 TikTok), segmented into fixed 10-second non-overlapping clips (**73 segments total**: 49 Facebook, 24 TikTok).
- **Valid Evaluation Set:** **69 valid clips** (46 Facebook, 23 TikTok). Four segments without usable speech or truncated to closing fragments (`FB5_seg07`, `FB6_seg09`, `FB8_seg13`, `TT2_seg11`) were marked `EXCLUDED` during annotation.
- **Ground Truth Annotation:** Five Filipino/English-fluent team members independently labeled all clips using Plutchik's 32-label wheel, followed by group consensus adjudication (`final_label`). Individual annotations and final consensus labels are included in `manual_results/`.
- **Ground Truth Characteristics (69 valid clips):** 21 of 32 Plutchik labels represented; **29.0% (20/69)** compound dyads; pre-consensus 5-rater Fleiss' kappa = `0.078` (40.0% mean pairwise petal-overlap agreement).

---

## 3. Submission Contents

| Path | Description |
| --- | --- |
| `ANNOTATION_GUIDELINES.md` | Full 32-label Plutchik coding scheme, Filipino cultural display-rule guidance, exclusion criteria, consensus protocol, and model scoring rules. |
| `manual_results/annotated_dataset_facebook - annotated_dataset_facebook.csv` | 5-rater individual labels and consensus `final_label` for the 49 Facebook clips (46 valid, 3 excluded). |
| `manual_results/annotated_dataset_tiktok - annotated_dataset_tiktok.csv` | 5-rater individual labels and consensus `final_label` for the 24 TikTok clips (23 valid, 1 excluded). |
| `manual_results/gemini.csv`, `gemini_run_sheet.csv` | Complete Gemini (`4 Neon`) outputs across all 73 clips × 5 modes (365 runs), including `chat_latency_s` and `latency_s_per_clip`. |
| `manual_results/qwen.csv`, `qwen_run_sheet.csv` | Complete `Qwen2.5-Omni-7B` outputs across all 73 clips × 5 modes (365 runs), including latency, token counts, and GPU metadata. |
| `evaluation/evaluate_models.py` | Zero-dependency Python script that scores all available model CSVs against Ground Truth using the 32-label Plutchik rules and exports one CSV per test. |
| `evaluation/01_criterion1_discrete_classification.csv` | Exact Accuracy, Petal Accuracy, Macro/Weighted F1, Format Adherence, and Dyad Usage per model × mode. |
| `evaluation/02_criterion2_intensity_sensitivity.csv` | Average Intensity Gap, signed gap, matched `n`, and predicted Level 1/2/3 distribution per model × mode. |
| `evaluation/03_criterion3_modality_ablation.csv` | 5-mode Petal & Exact Accuracy comparison and fusion gains (`TAV − T`, `TA − T`, `TV − T`, `TAV − AV`). |
| `evaluation/04_criterion4_hallucination_audit_template.csv` | Ready-to-grade manual audit sheet for `TAV` explanations (69 valid clips per model). |
| `evaluation/05_criterion5_inference_efficiency.csv` | Mean, median, SD, min, max latency (`s/clip`) and overhead vs. `T`. |
| `evaluation/06_summary_table_TAV.csv` | Consolidated `TAV` summary table used for Paper Table 1. |
| `evaluation/07_supporting_modality_reliance_and_flips.csv` | Primary modality reliance (`text`/`audio`/`video` %) and cross-modal flip rates from `T`. |
| `evaluation/08_ground_truth_and_iaa.csv` | Ground Truth distribution and 5-rater inter-annotator agreement (Fleiss' kappa, pairwise agreement). |
| `evaluation/09_per_clip_scored_all_models.csv` | Full clip-by-clip scored predictions across all models and modes. |
| `evaluation/generate_figures.py` | Zero-dependency Python script generating publication-ready SVG/PNG charts directly from `evaluation/*.csv`. |
| `evaluation/figures/` | Generated charts (`fig1_modality_ablation`, `fig2_intensity_distribution`, `fig3_modality_reliance_and_latency` in `.png` and `.svg`). |
| `notebooks/qwen_manual_runs_kaggle.ipynb` | Kaggle 2× T4 notebook used to run `Qwen2.5-Omni-7B` (4-bit NF4) across all 365 clip-mode runs. |
| `notebooks/qwen_omni_colab.ipynb` | Google Colab notebook variant for `Qwen2.5-Omni-7B`. |
| `tools/` | Utility scripts for importing group clips (`import_group_clips.py`), creating manual chat batches (`make_manual_batches.py`), validating/collecting manual answers (`collect_manual_answers.py`), and offline dummy testing (`make_dummy_data.py`). |
| `src/` | Automated preprocessing and API pipeline (`segment.py`, `transcribe.py`, `prompts.py`, `labels.py`, `build_inputs.py`, `parse.py`, `run.py`, `summary.py`, `sheets.py`, and `models/` wrappers). |
| `config.yaml`, `requirements.txt`, `.env.example` | Configuration, Python dependencies, and environment variable template (no credentials committed). |

---

## 4. Tools, Dependencies, and Attribution

### Third-Party Tools, Models, and Libraries
- **Models:** Google Gemini (`4 Neon`), Alibaba `Qwen2.5-Omni-7B` (Hugging Face, 4-bit NF4 via `bitsandbytes`), and MLLM 3 (TBD; OpenAI API wrapper also included in `src/`).
- **Speech & Media Processing:** `ffmpeg` (segmentation, audio extraction, muted video creation) and `faster-whisper` (Taglish speech transcription).
- **Compute & Runtime:** Python 3.10+, Kaggle 2× T4 GPUs (for Qwen runs), Google Sheets API (optional export).

### Team's Original Contributions
- Curating and segmenting the Philippine political street-interview clip corpus.
- Designing the 32-label Plutchik prompting schema, 5-mode ablation protocol, and 5-rater consensus annotation ground truth.
- Implementing the preprocessing/batching utilities (`src/`, `tools/`), Kaggle inference notebook (`notebooks/qwen_manual_runs_kaggle.ipynb`), 32-label evaluation script (`evaluation/evaluate_models.py`), and figure generator (`evaluation/generate_figures.py`).

---

## 5. Setup and Execution

### A. Reproduce All Evaluation Tables and Figures (Recommended)
The evaluation and plotting scripts use only the Python standard library—no `pip install` or API keys are required:

```bash
# 1. Recompute all 9 evaluation CSVs from manual_results/
python3 evaluation/evaluate_models.py

# 2. Regenerate Figures 1–3 (SVG; PNG also generated on macOS via qlmanage/sips)
python3 evaluation/generate_figures.py
```

When the third model's CSV (MLLM 3) is added to `manual_results/`, re-running these two commands automatically updates all CSVs and figures to include all three models.

### B. Run Qwen2.5-Omni-7B Inference (Kaggle)
1. Upload the clip dataset (from Google Drive) as a Kaggle Dataset.
2. Open `notebooks/qwen_manual_runs_kaggle.ipynb` on Kaggle with a **2× T4 GPU** accelerator.
3. Run all cells to generate `qwen.csv` across all 365 clip-mode runs.

### C. Run the Preprocessing / API Pipeline (Optional)
```bash
pip install -r requirements.txt      # requires system ffmpeg
cp .env.example .env                 # add GEMINI_API_KEY / OPENAI_API_KEY (never commit .env)

# Offline smoke test with dummy data
python3 tools/make_dummy_data.py
python3 -m src.run --models mock --dummy-transcripts

# Prepare and collect manual batch runs
python3 tools/make_manual_batches.py
python3 tools/collect_manual_answers.py
```

---

## 6. Expected Outputs and Current Results Summary

Running `evaluation/evaluate_models.py` produces the 9 structured CSVs in `evaluation/`, and `evaluation/generate_figures.py` produces 3 charts in `evaluation/figures/`.

### Current Full-Multimodal (`TAV`) Summary (69 Valid Clips)

| Metric | Gemini (`4 Neon`) | Qwen (`Qwen2.5-Omni-7B`) | MLLM 3 |
| --- | :---: | :---: | :---: |
| Format Adherence | 100.0% | 98.6% | Pending |
| Exact Accuracy | 30.4% | 15.9% | Pending |
| Petal Accuracy (`TAV`) | 65.2% | 42.0% | Pending |
| Petal Accuracy (`T` Only) | 71.0% | 46.4% | Pending |
| Fusion Gain (`TAV − T`) | −5.8% | −4.3% | Pending |
| Macro F1 | 0.183 | 0.070 | Pending |
| Avg. Intensity Gap (Matched) | 0.40 (30 clips) | 0.45 (20 clips) | Pending |
| Dyad Usage (GT = 29.0%) | 5.8% | 0.0% | Pending |
| Hallucination Rate (`TAV`) | Pending manual audit | Pending manual audit | Pending |
| Avg. Latency (`TAV`, s/clip) | 2.71 s | 8.44 s | Pending |

---

## 7. Known Limitations, Ethics, and AI Use Declaration

### Known Limitations & Pending Components
- **Pending Runs:** MLLM 3 and manual Criterion 4 hallucination grading (`evaluation/04_criterion4_hallucination_audit_template.csv`) are currently in progress; all scripts are pre-configured to incorporate them automatically once completed.
- **Dataset Size & Class Balance:** Across the 69 valid unscripted clips, 11 of the 32 Plutchik labels (including intense states like *rage*, *terror*, and *ecstasy*) did not occur.
- **Execution Differences:** `Qwen2.5-Omni-7B` ran clip-by-clip under 4-bit quantization on Kaggle GPUs, whereas Gemini ran manually in batches of up to 10 clips per chat (yielding batch-averaged per-clip latency and possible minor within-batch carry-over).
- **Observer Ground Truth:** Because archival street interviews preclude self-reports, ground truth relies on 5-rater consensus (pre-consensus Fleiss' kappa = `0.078`).

### Ethical & Privacy Considerations
- All video clips are sourced from publicly available social-media vox-pop interviews. No private user data, personally identifiable contact information, or API credentials are stored in this repository.

### Generative AI Use Declaration
- Generative AI coding assistants (Claude / Antigravity) were used to assist in drafting pipeline utilities, evaluation scripts, and documentation; all code, experimental outputs, annotations, and analytical claims were reviewed and verified by the team in accordance with course GenAI policy.
