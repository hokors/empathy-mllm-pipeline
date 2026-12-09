# EMPATHY Group __ — MLLM Emotion Recognition on Filipino Political Short Videos
**Pipeline component (Member 4: MLLM prompt & API pipeline).** Team members: _fill in_.

## Overview
Each source video (5 street interviews + 5 vlogs) is cut into fixed 10 s, non-overlapping segments. Each segment is sent as a
**fresh, independent call** (no history / no temporal context) to three multimodal LLMs, in five input modes, and the model must
return one of **32 Plutchik labels** (24 petal labels: 8 petals numbered 0-7 clockwise x 3 intensity levels: 1 mild, 2 basic, 3 intense; plus the 8 primary dyads, which have no level), the
main modality that drove the label (text, audio or video), plus a
written explanation. Output goes to `results/*.jsonl` and, optionally, a Google Sheet, for scoring against the human labels.

Models: Gemini Flash (`gemini-3.8-flash`), GPT (`gpt-5.4-mini` for text/frames, `gpt-audio-1.5` when audio is used), Qwen-Omni (local, Colab).
Modes: `T` text | `TA` text+audio | `TV` text+video (muted) | `AV` audio+video (no transcript) | `TAV` all.

## Contents
| Path | What |
|---|---|
| `config.yaml` | models, modes, segment length, Whisper, Sheets settings |
| `src/segment.py` | ffmpeg: 10 s segments, audio (.wav), muted video, 5 frames/segment |
| `src/transcribe.py` | local Whisper (faster-whisper) transcript per segment |
| `src/prompts.py`, `src/labels.py` | the single shared prompt; 32-label set (24 petal labels + 8 dyads) + is_dyad/petal_id/petal/level lookup |
| `src/build_inputs.py` | which files each mode sends |
| `src/models/` | Gemini, GPT, Qwen-Omni wrappers + offline `mock` model |
| `src/run.py` | main loop (model x mode x segment), retries, resumable, Sheets sync |
| `src/parse.py` | JSON parsing; labels outside the 32 -> `INVALID`; main_modality check |
| `src/sheets.py` | Google Sheets output (optional) |
| `src/summary.py` | health check: valid %, errors, latency, tokens |
| `notebooks/qwen_omni_colab.ipynb` | runs Qwen-Omni on a Colab GPU |
| `tools/make_dummy_data.py` | creates 2 fake videos to test everything offline |
| `data/videos.csv` | `video_id,path,type` (only for cutting your own videos; for the group clips use `tools/import_group_clips.py` instead; see `data/videos.example.csv`; put source videos in `data/videos/`) |
| `tools/make_manual_batches.py` | ready-made folders for the manual Gemini/ChatGPT runs: one per chat, 10 clips each, with the filled prompt and the files to attach |
| `tools/collect_manual_answers.py` | reads the pasted replies (`answer.txt`), checks them, and writes `results.csv` in the pipeline's column format |

## Setup
```bash
pip install -r requirements.txt      # + ffmpeg installed on the system
cp .env.example .env                 # fill in GEMINI_API_KEY, OPENAI_API_KEY (use PAID tier keys), optional Sheets vars
```
**Google Sheets (optional):** create a Google Cloud service account, save its JSON key to `secrets/sa.json`, share the target sheet
with the service account's email as Editor, set `GSHEET_ID` and `GOOGLE_SERVICE_ACCOUNT_JSON` in `.env`.

## Run
```bash
python tools/make_dummy_data.py                       # optional: dummy data
python -m src.run --models mock --dummy-transcripts   # offline test of the whole loop
python -m src.run --models gemini gpt --limit 3       # small paid dry run: check cost and latency first
python -m src.run --models gemini gpt                 # full run (segments + Whisper are done automatically)
python -m src.summary                                 # health check
python -m src.sheets                                  # re-sync all results to the Google Sheet
```
Qwen-Omni: open `notebooks/qwen_omni_colab.ipynb` in Colab (GPU). Runs are resumable; failed calls are retried on the next run.

## Output
`results/{model}_{mode}.jsonl`, one line per segment: `video_id, platform, source_video, segment, type, seg_idx, start, end, model, model_id, mode,
label, is_dyad, petal_id, petal, level, main_modality, modality_valid, valid, explanation, latency_s, input_tokens, output_tokens, error, raw_output`. Join with the human labels on
`platform + source_video (video_id in their CSV) + segment`. Exact match = `label`; petal ("leaf") match = `petal` (or `petal_id`). `modality_valid = false` = the model
cited an input it was not given in that mode.

## Third-party components
Whisper via faster-whisper; Gemini API (Google); OpenAI API; Qwen-Omni (Alibaba, Hugging Face); ffmpeg. The pipeline code, prompt and
label scheme are the team's own work.

## Known limitations
- Tested offline with the mock model and dummy videos only. **Not yet tested:** real Gemini/GPT/Qwen calls (no keys in the dev sandbox), Whisper on real speech (model download blocked there), the real Google Sheet, and Qwen-Omni on GPU.
- GPT has no native video: video modes send 5 sampled frames. Audio modes use an audio model; whether it accepts frames + audio together must be verified on the first dry run (failures are logged in `error`).
- Gemini 3.x ignores sampling parameters, so temperature cannot be pinned; repeat runs may differ slightly.
- An emotion change inside a 10 s segment gets one label (stated limitation). Whisper may mis-transcribe Tagalog/Taglish.
- Model IDs change often: confirm them in `config.yaml` before the full run.
- Temporal context (feeding previous answers) is intentionally not used.

## AI-use note
Pipeline code was drafted with the help of Claude (Anthropic) and then reviewed/tested by the team. Declare per the course GenAI policy.
