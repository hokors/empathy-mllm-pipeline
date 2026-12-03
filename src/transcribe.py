"""Local Whisper (faster-whisper) transcript for every segment -> data/transcripts.csv. Resumable."""
import argparse

import pandas as pd

from .common import load_config, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--dummy", action="store_true", help="skip Whisper, write placeholder text (offline tests)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    segs = pd.read_csv(p(cfg["paths"]["segments_csv"]))
    out_path = p(cfg["paths"]["transcripts_csv"])
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["video_id", "seg_idx", "text", "language"])
    have = set(zip(done.video_id, done.seg_idx))
    model = None
    rows = done.to_dict("records")
    for s in segs.itertuples():
        if (s.video_id, s.seg_idx) in have:
            continue
        if args.dummy:
            text, lang = f"[dummy transcript {s.video_id} segment {s.seg_idx}]", "xx"
        else:
            if model is None:
                from faster_whisper import WhisperModel
                w = cfg["whisper"]
                model = WhisperModel(w["model_size"], device=w["device"], compute_type=w["compute_type"])
            parts, info = model.transcribe(s.audio_path, language=cfg["whisper"]["language"], vad_filter=True, beam_size=5)
            text, lang = " ".join(x.text.strip() for x in parts).strip(), info.language
        rows.append(dict(video_id=s.video_id, seg_idx=s.seg_idx, text=text, language=lang))
        print(f"{s.video_id}/{s.seg_idx}: {text[:70]}")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"{len(rows)} transcripts -> {out_path}")


if __name__ == "__main__":
    main()
