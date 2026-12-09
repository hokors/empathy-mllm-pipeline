"""Import the group's pre-cut clips (the group's EMPATHY repo) instead of cutting/transcribing them here.

For every clip in <repo>/Segmented_Clips/<Facebook|TikTok>/<n>/ it writes, under data/segments/<fbN|ttN>/:
  segXX.mp4         copy of full/<n>_full_segXX.mp4   (video + audio)
  segXX_muted.mp4   copy of video/<n>_video_segXX.mp4 (muted; the same file the manual runs attach)
  segXX.wav         16 kHz mono from audio/<n>_audio_segXX.mp3
  segXX_frames/     5 evenly spaced JPEG frames
and writes data/segments.csv + data/transcripts.csv. Transcripts use the group's `corrected sentence`
(falling back to Whisper's `sentence` when a row has no correction). Then run the models with --no-prepare.

  .venv\\Scripts\\python -I tools\\import_group_clips.py --repo "C:\\path\\to\\EMPATHY-main\\EMPATHY-main"
Re-running overwrites cleanly.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PLATFORMS = {"Facebook": "fb", "TikTok": "tt"}
N_FRAMES = 5


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def has_audio(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip()
    return bool(out)


def mmss(t):
    m, s = t.strip().split(":")
    return int(m) * 60 + float(s)


def read_transcripts(path):
    """-> {segment number (1-based): (start, end, text)} in file order; row i is segment i."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("timestamp") or "").strip()]
    for i, r in enumerate(rows, 1):
        start, end = (mmss(x) for x in r["timestamp"].split("-"))
        text = (r.get("corrected sentence") or "").strip() or (r.get("sentence") or "").strip()
        out[i] = (start, end, text)
    return out


def rel(x):
    return os.path.relpath(x, ROOT)  # relative paths keep the project portable (Colab, other PCs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="the group repo folder that contains Segmented_Clips/")
    ap.add_argument("--out", default="data/segments")
    args = ap.parse_args()
    clips_root = Path(args.repo) / "Segmented_Clips"
    if not clips_root.is_dir():
        sys.exit(f"not found: {clips_root}")
    out_root = ROOT / args.out
    if out_root.exists():
        shutil.rmtree(out_root)

    seg_rows, tr_rows, problems = [], [], []
    for platform, prefix in PLATFORMS.items():
        vids = sorted((d for d in (clips_root / platform).iterdir() if d.is_dir()), key=lambda d: int(d.name))
        for vdir in vids:
            n = vdir.name
            vid = f"{prefix}{n}"
            trs = read_transcripts(vdir / "transcripts" / "transcript.csv")
            fulls = sorted((vdir / "full").glob(f"{n}_full_seg*.mp4"))
            print(f"{platform} {n} -> {vid}: {len(fulls)} clips")
            for full in fulls:
                seg = re.search(r"(seg\d+)", full.stem).group(1)
                k = int(seg[3:])
                muted_src = vdir / "video" / f"{n}_video_{seg}.mp4"
                audio_src = vdir / "audio" / f"{n}_audio_{seg}.mp3"
                for f in (muted_src, audio_src):
                    if not f.exists():
                        problems.append(f"missing {f}")
                if k not in trs:
                    problems.append(f"no transcript row for {platform} {n} {seg}")
                if muted_src.exists() and has_audio(muted_src):
                    problems.append(f"{muted_src} still has an audio track")

                d = out_root / vid
                frames = d / f"{seg}_frames"
                frames.mkdir(parents=True, exist_ok=True)
                mp4, muted, wav = d / f"{seg}.mp4", d / f"{seg}_muted.mp4", d / f"{seg}.wav"
                shutil.copy2(full, mp4)
                if muted_src.exists():
                    shutil.copy2(muted_src, muted)
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_src if audio_src.exists() else full),
                     "-vn", "-ac", "1", "-ar", "16000", str(wav)])
                length = duration(mp4)
                run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", f"fps={N_FRAMES / length:.5f},scale=-2:512",
                     "-frames:v", str(N_FRAMES), "-q:v", "4", str(frames / "f%02d.jpg")])

                start, end, text = trs.get(k, (None, None, ""))
                seg_rows.append(dict(video_id=vid, platform=platform, source_video=int(n), segment=seg, type="",
                                     seg_idx=k, start=start, end=end, video_path=rel(mp4), muted_path=rel(muted),
                                     audio_path=rel(wav), frames_dir=rel(frames)))
                tr_rows.append(dict(video_id=vid, seg_idx=k, text=text, language=""))

    (ROOT / "data").mkdir(exist_ok=True)
    pd.DataFrame(seg_rows).to_csv(ROOT / "data" / "segments.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(ROOT / "data" / "transcripts.csv", index=False)
    print(f"{len(seg_rows)} segments -> data/segments.csv, data/transcripts.csv")
    empty = sum(1 for r in tr_rows if not r["text"])
    if empty:
        print(f"note: {empty} segment(s) have no transcript text")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
