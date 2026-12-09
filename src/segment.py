"""Cut each source video into fixed, non-overlapping segments with ffmpeg.
Per segment it writes: <id>.mp4 (video+audio), <id>_muted.mp4, <id>.wav (16 kHz mono), frames/*.jpg
and records everything in data/segments.csv."""
import argparse
import subprocess
from pathlib import Path

import pandas as pd

import os

from .common import ROOT, load_config, p


def _duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def _run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def segment_video(video_id, video_path, out_root, seconds, min_last, n_frames):
    dur = _duration(video_path)
    rows, idx, start = [], 0, 0.0
    while start < dur - 1e-3:
        end = min(start + seconds, dur)
        if end - start < min_last:  # drop tiny trailing piece
            break
        d = Path(out_root) / video_id
        (d / f"{idx:04d}_frames").mkdir(parents=True, exist_ok=True)
        base = d / f"{idx:04d}"
        seg_mp4, muted, wav = Path(f"{base}.mp4"), Path(f"{base}_muted.mp4"), Path(f"{base}.wav")
        length = end - start
        _run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(video_path),
              "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-c:a", "aac", str(seg_mp4),
              "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", str(muted),
              "-map", "0:a:0?", "-vn", "-ac", "1", "-ar", "16000", str(wav)])
        # n evenly spaced frames across the segment
        fps = n_frames / length
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(seg_mp4), "-vf", f"fps={fps:.5f},scale=-2:512",
              "-frames:v", str(n_frames), "-q:v", "4", str(d / f"{idx:04d}_frames" / "f%02d.jpg")])
        rel = lambda x: os.path.relpath(x, ROOT)  # relative paths keep the project portable (Colab, instructor's PC)
        rows.append(dict(video_id=video_id, seg_idx=idx, start=round(start, 3), end=round(end, 3),
                         video_path=rel(seg_mp4), muted_path=rel(muted), audio_path=rel(wav),
                         frames_dir=rel(d / f"{idx:04d}_frames")))
        idx += 1
        start += seconds
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    videos = pd.read_csv(p(cfg["paths"]["videos_csv"]))
    s = cfg["segment"]
    rows = []
    for v in videos.itertuples():
        src = p(v.path)
        print(f"segmenting {v.video_id} ({src.name})")
        rows += segment_video(v.video_id, src, p(cfg["paths"]["segments_dir"]),
                              s["seconds"], s["min_last_seconds"], s["frames_per_segment"])
    out = pd.DataFrame(rows)
    out["segment"] = [f"seg{i + 1:02d}" for i in out["seg_idx"]]
    extra = [c for c in ("platform", "source_video", "type") if c in videos.columns]
    out = out.merge(videos[["video_id"] + extra], on="video_id", how="left")
    out.to_csv(p(cfg["paths"]["segments_csv"]), index=False)
    print(f"{len(out)} segments -> {cfg['paths']['segments_csv']}")


if __name__ == "__main__":
    main()
