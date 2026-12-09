# EMPATHY Term Project — MLLM Emotion Recognition Pipeline (Member 4)

Context for Claude Code. Put this file in the repo root (`mllm_pipeline/CLAUDE.md`).

## Project
- **Course:** EMPATHY (empathic computing), DLSU. A five-member group. Deliverables are a 4–6 page conference-style paper (PDF, APA, at least 10 references, with an AI Use Declaration) and a code submission (ZIP or GitHub link with a README).
- **Topic:** MLLM emotion recognition on Filipino political short videos. Speech is Tagalog, English, or a mix.
- **My role:** Member 4, the MLLM prompt and API pipeline engineer. I build and run the pipeline that sends every segment to each model and stores the outputs. Member 5 does the scoring.

## Decisions (final, agreed with the instructor)
- **Data:** 10 videos (5 street interviews and 5 vlogs).
- **Segmentation:** fixed segments of about 10 s with **no overlap**. An emotion change inside a segment is a stated limitation.
- **No temporal context.** Each segment is a fresh, independent call with no chat history, per the instructor. Temporal context goes in Future Work.
- **Labels:** 32 Plutchik labels: 24 petal labels (8 petals × 3 intensity levels; group decision, 2026-12-04, replacing the earlier 16-label set) + the 8 primary dyads (love, submission, awe, disapproval, remorse, contempt, aggressiveness, optimism; added 2026-12-09). Dyads have no level; `petal` = `disgust+anger`, `petal_id` = `5+6`. Confirm the instructor knows and the human annotators use the same 32.
  - Petals are numbered **0–7 clockwise** from joy. Levels: **1 = mild** (outer ring), **2 = basic** (middle), **3 = intense** (centre).
  - 0 joy: serenity, joy, ecstasy · 1 trust: acceptance, trust, admiration · 2 fear: apprehension, fear, terror · 3 surprise: distraction, surprise, amazement
  - 4 sadness: pensiveness, sadness, grief · 5 disgust: boredom, disgust, loathing · 6 anger: annoyance, anger, rage · 7 anticipation: interest, anticipation, vigilance
- **Main modality:** every output also names the ONE input that most influenced the label (`text`, `audio` or `video`, limited to the inputs that mode receives). `modality_valid = false` means the model named an input it wasn't given.
- **Two match types** (Member 5 scores these): an **exact** label match and a **petal ("leaf")** match.
- **Models:** Gemini Flash, GPT, Qwen-Omni.
- **Modes:** `T` (text), `TA` (text+audio), `TV` (text+video, muted), `AV` (audio+video, no transcript), `TAV` (all three).
- **Whisper** (local, through faster-whisper) produces the transcripts.
- **Every output includes an explanation** (the reasoning).
- **Outputs** go to `results/*.jsonl` and, optionally, a Google Sheet.
- **No heatmaps.**
- **Evaluation criteria** (from MLLM emotion benchmarks), scored by Member 5:
  1. Discrete classification: exact accuracy, group (petal) accuracy, macro-F1
  2. Intensity sensitivity: level accuracy within the correct petal
  3. Cross-modal fusion gain: accuracy per mode compared with `T`
  5. Hallucination rate: explanations citing visual or audio cues that aren't in the clip
  7. Latency: seconds per call, from `latency_s`
- **Key references:** Lian et al. (2025) AffectGPT / MER-UniBench; Zhang et al. (2025) MME-Emotion; Belikova & Kosenko (2024) SemEval-2024 Task 3.

## Model IDs (in `config.yaml`; confirm before the full run)
- **Gemini:** `gemini-3.8-flash` (fallback `gemini-3.6-flash`). It takes native video and audio. Gemini 3.x ignores temperature.
- **GPT:** `gpt-5.4-mini` for T and TV (text plus 5 sampled frames, since GPT has no native video), and `gpt-audio-1.5` for TA, AV and TAV.
- **Qwen-Omni:** `Qwen/Qwen3-Omni-30B-A3B-Instruct`, which needs an A100 or L4. On a T4, use `Qwen/Qwen2.5-Omni-7B`. It runs locally in `notebooks/qwen_omni_colab.ipynb`.

## Pipeline layout
```
config.yaml            models, modes, segment length, Whisper, Sheets
data/videos.csv        video_id,path,type  (see data/videos.example.csv); not needed for the group clips
tools/import_group_clips.py  copies the group's 73 pre-cut clips + corrected transcripts into data/ (then run with --no-prepare)
tools/make_manual_batches.py   one folder per chat for the manual app runs (prompt.txt with transcripts, files to attach, answer.txt); 10 clips/chat; AV/TAV attach the full video with sound
tools/collect_manual_answers.py  reads the answer.txt files, checks every clip/label/modality, writes results.csv
src/segment.py         ffmpeg -> per segment: .mp4, _muted.mp4, .wav (16 kHz mono), 5 frames
src/transcribe.py      faster-whisper -> data/transcripts.csv (resumable)
src/prompts.py         one shared prompt; JSON reply {"label","main_modality","explanation"}
src/labels.py          32 labels (24 petal + 8 dyads) + is_dyad / petal_id (0-7 clockwise) / petal / level lookup
src/build_inputs.py    which files each mode sends
src/models/            gemini.py, gpt.py, qwen_omni.py, mock.py (offline)
src/run.py             model x mode x segment loop, retries, resumable, Sheets sync
src/parse.py           JSON parse; labels outside the 32 -> "INVALID"; main_modality check
src/sheets.py          Google Sheets output (optional); `python -m src.sheets` resyncs
src/summary.py         valid %, errors, latency, tokens per model x mode
tools/make_dummy_data.py   2 fake videos for offline testing
```
**Output row:** `video_id, platform, source_video, segment, type, seg_idx, start, end, model, model_id, mode, label, is_dyad, petal_id, petal, level, main_modality, modality_valid, valid, explanation, latency_s, input_tokens, output_tokens, error, raw_output`. Join with the human labels on `platform + source_video (video_id in their CSV) + segment`.

## Requirements
- **Software:** Python 3.10+, `pip install -r requirements.txt`, and **ffmpeg** on the PATH.
- **`.env`** (copied from `.env.example`): `GEMINI_API_KEY`, `OPENAI_API_KEY`. Use **paid tier** keys, so the clips aren't used for training and you avoid rate limits.
- **Data:** the videos in `data/videos/` and `data/videos.csv` filled in. Segments and transcripts are generated automatically.
- **Qwen-Omni:** a Colab GPU.
- **Optional Google Sheets:** a service account JSON in `secrets/sa.json`, the sheet shared with that account's email as Editor, and `GSHEET_ID` plus `GOOGLE_SERVICE_ACCOUNT_JSON` in `.env`.
- **Whisper `large-v3`** is a big download and slow on a CPU. Use `small` or `tiny` for tests.

## How to test
1. **Offline:**
   `python tools/make_dummy_data.py` then `python -m src.run --models mock --dummy-transcripts` then `python -m src.summary`
2. **Paid dry run:**
   - Put 1 or 2 real clips in `data/videos.csv`.
   - Delete `results/`, `data/segments/` and `data/segments.csv` (the old dummy outputs).
   - Run `python -m src.run --models gemini gpt --limit 2` then `python -m src.summary`.
3. **Full run:** `python -m src.run --models gemini gpt`. It's resumable, and failed rows are retried on the next run.

## Status: what is NOT tested yet
- Real Gemini and GPT API calls (they were only checked against fake clients).
- Whether `gpt-audio-1.5` accepts **frames + audio together** (AV and TAV). If it doesn't, the fix is either to send audio only for GPT AV/TAV and document it, or to use two calls.
- Whisper on real Tagalog/Taglish speech.
- The real Google Sheet (only tested with a stub).
- Qwen-Omni on a GPU (`src/models/qwen_omni.py` has never run).
- A video with no audio track may make the ffmpeg `.wav` step fail in `segment.py`.

## Rules
- Never commit `.env`, `secrets/`, or videos.
- Remove or anonymize private interviewees' names in transcripts and results before committing.
- Keep the code consistent with the paper's methodology: the same prompt for all models, no temporal context, the 32 labels.
- Declare AI-assisted code in the AI Use Declaration.
