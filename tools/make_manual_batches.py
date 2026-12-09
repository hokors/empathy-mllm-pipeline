"""Make ready-to-run folders for the MANUAL chat-app runs (Gemini / ChatGPT), N clips per chat.

One folder per chat, e.g. <out>/T-01/ :
  prompt.txt   the full prompt, transcripts already filled in: paste it as is
  <media>      exactly the files to attach for that mode (select all of them and drag into the chat)
  answer.txt   empty: paste the model's whole reply here
plus <out>/run_sheet.csv (one row per clip x mode: which chat it is in) and <out>/README.txt.

Files per clip, by mode (1 file per clip, so 10 clips = 10 attachments):
  T    none (transcript is in the prompt)
  TA   audio/<n>_audio_segXX.mp3
  TV   video/<n>_video_segXX.mp4  (muted)
  AV   full/<n>_full_segXX.mp4    (video WITH its sound; no transcript)
  TAV  full/<n>_full_segXX.mp4    + transcript
A batch never mixes platforms, because file names don't include the platform.

  .venv\\Scripts\\python -I tools\\make_manual_batches.py --repo "C:\\...\\EMPATHY-main\\EMPATHY-main" --out D:\\projects\\empathy\\manual_runs\\gemini --model "Gemini (Neon 4)"
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.prompts import allowed_modalities, build_prompt  # noqa: E402

PLATFORMS = {"Facebook": "FB", "TikTok": "TT"}
MODES = ["T", "TA", "TV", "AV", "TAV"]
MEDIA = {"TA": ("audio", "audio", "audio"), "TV": ("video", "video", "video"),
         "AV": ("full", "full", "video"), "TAV": ("full", "full", "video")}  # mode -> (folder, file infix, list key)
INPUTS = {
    "T": "a transcript of the words spoken",
    "TA": "a transcript of the words spoken and the audio (the speaker's voice)",
    "TV": "a transcript of the words spoken and the video (the speaker's face and body), without sound",
    "AV": "the video with its sound (the speaker's voice, face and body)",
    "TAV": "a transcript of the words spoken and the video with its sound (the speaker's voice, face and body)",
}


def label_block():
    """The label list, word for word as in the pipeline's single-clip prompt (src/prompts.py)."""
    p = build_prompt("T", "x")
    block = p[p.index("Choose exactly ONE label"):p.index("You are given ONLY")]
    return block.replace("Choose exactly ONE label", "For each clip, choose exactly ONE label", 1)


def batch_prompt(mode, clips):
    has_t = mode in ("T", "TA", "TV", "TAV")
    allowed = " or ".join(f'"{m}"' for m in allowed_modalities(mode))
    lines = []
    for i, c in enumerate(clips, 1):
        line = f"{i}. clip_id: {c['clip_id']}"
        if mode in MEDIA:
            line += f" | file: {c['file']}"
        lines.append(line)
        if has_t:
            lines.append(f'   Transcript: """{c["text"] or "(no speech detected)"}"""')
    return (
        "You are annotating the emotion expressed by the speaker in each of several short (about 10 seconds) segments of "
        "Filipino political videos (street interviews or vlogs). Speech may be Tagalog, English, or a mix.\n\n"
        "Judge every clip separately, as if it were the only one. Do not compare clips, do not let one clip influence "
        "another, and do not assume the clips are related.\n\n"
        + label_block()
        + f"For each clip you are given ONLY: {INPUTS[mode]}."
        + (" The attached files are matched to clips by file name, as listed below." if mode in MEDIA else "")
        + " Base your answer strictly on what is present in these inputs. Do not describe or assume any facial expression, "
        "tone of voice or words that you cannot actually perceive in them.\n\n"
        "Reply with JSON only, no other text: a JSON array with one object per clip, in the same order as the list below:\n"
        '[{"clip_id": "<the clip ID exactly as written below>", "label": "<one of the 32 labels, the word only>", '
        f'"main_modality": "<the ONE input that most influenced your label: {allowed}>", '
        '"explanation": "<2-4 sentences giving concrete evidence for the label and saying which input '
        '(words, voice, or face/body) supports it>"}]\n\n'
        "Clips:\n" + "\n".join(lines) + "\n"
    )


def read_transcripts(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("timestamp") or "").strip()]
    return {i: ((r.get("corrected sentence") or "").strip() or (r.get("sentence") or "").strip())
            for i, r in enumerate(rows, 1)}


def load_clips(clips_root):
    """-> {platform: [clip dicts in order]}"""
    out = {}
    for platform, code in PLATFORMS.items():
        out[platform] = []
        for vdir in sorted((d for d in (clips_root / platform).iterdir() if d.is_dir()), key=lambda d: int(d.name)):
            n = vdir.name
            trs = read_transcripts(vdir / "transcripts" / "transcript.csv")
            for full in sorted((vdir / "full").glob(f"{n}_full_seg*.mp4")):
                seg = re.search(r"(seg\d+)", full.stem).group(1)
                out[platform].append(dict(platform=platform, source_video=int(n), segment=seg, vdir=vdir,
                                          clip_id=f"{code}{n}_{seg}", text=trs.get(int(seg[3:]), "")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help='as written in the app picker, e.g. "Gemini (Neon 4)"')
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()
    clips_root = Path(args.repo) / "Segmented_Clips"
    out = Path(args.out)
    if out.exists():
        if any(f.stat().st_size for f in out.glob("*/answer.txt")):
            sys.exit(f"{out} already has answers in it; not overwriting. Use another --out.")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    clips = load_clips(clips_root)

    per_mode = sum(-(-len(c) // args.batch) for c in clips.values())
    width = max(2, len(str(per_mode)))  # T-01 .. T-08, or T-001 .. T-073 for 1 clip per chat
    sheet, chats = [], []
    for mode in MODES:
        k = 0
        for platform in PLATFORMS:
            cl = clips[platform]
            for b in range(0, len(cl), args.batch):
                k += 1
                chat = f"{mode}-{k:0{width}d}"
                d = out / chat
                d.mkdir()
                batch = [dict(c) for c in cl[b:b + args.batch]]
                for c in batch:
                    if mode in MEDIA:
                        folder, infix, _ = MEDIA[mode]
                        ext = "mp3" if folder == "audio" else "mp4"
                        src = c["vdir"] / folder / f"{c['source_video']}_{infix}_{c['segment']}.{ext}"
                        if not src.exists():
                            sys.exit(f"missing {src}")
                        shutil.copy2(src, d / src.name)
                        c["file"] = src.name
                    sheet.append(dict(chat=chat, mode=mode, clip_id=c["clip_id"], platform=platform,
                                      source_video=c["source_video"], segment=c["segment"], file=c.get("file", "")))
                (d / "prompt.txt").write_text(batch_prompt(mode, batch), encoding="utf-8")
                (d / "answer.txt").write_text("", encoding="utf-8")
                chats.append((chat, platform, batch[0]["clip_id"], batch[-1]["clip_id"], len(batch)))

    with open(out / "run_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    checklist = "\n".join(f"[ ] {c:8} {p:8} {a} .. {z}  ({n} clips)" for c, p, a, z, n in chats)
    (out / "README.txt").write_text(
        f"Manual runs for: {args.model}   ({len(chats)} chats, {args.batch} clips per chat)\n\n"
        "For each folder below, in order:\n"
        "  1. Open a NEW chat (memory / saved info OFF). Pick the same model every time.\n"
        "  2. Open prompt.txt, copy ALL of it, paste it into the chat.\n"
        "  3. Attach every .mp3/.mp4 in the folder (T folders have none). Then send.\n"
        "  4. Copy the whole reply into answer.txt and save. If the reply is cut off, type \"continue\"\n"
        "     in the same chat and paste that part too.\n"
        "  5. Tick the box below. Write the date and exact model name at the top of answer.txt if it changed.\n\n"
        "Never put two folders in the same chat.\n\n" + checklist + "\n", encoding="utf-8")
    print(f"{len(chats)} chats, {len(sheet)} clip-runs -> {out}")


if __name__ == "__main__":
    main()
