"""Main loop: model x mode x segment -> one fresh API call each -> results/{model}_{mode}.jsonl (+ Google Sheet).
Resumable: finished (valid-call) rows are skipped on re-run; failed rows are retried.

  python -m src.run --models gemini gpt --modes T TA TV AV TAV
  python -m src.run --models mock --limit 4          # offline test
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .build_inputs import build_inputs
from .common import load_config, p
from .models import get_model
from .parse import parse_output
from .prompts import build_prompt
from .sheets import SheetsSink


def load_done(path):
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done.add((r["video_id"], int(r["seg_idx"])))
    return done


def call_with_retry(model, prompt, inputs, mode, retries, base):
    last = None
    for a in range(retries + 1):
        try:
            return model.generate(prompt, inputs, mode), None
        except Exception as e:  # rate limit, network, blocked, unsupported input...
            last = f"{type(e).__name__}: {e}"[:500]
            if a < retries:
                time.sleep(base * 2 ** a)
    return None, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+")
    ap.add_argument("--limit", type=int, help="only the first N segments (cost/latency dry run)")
    ap.add_argument("--no-prepare", action="store_true")
    ap.add_argument("--dummy-transcripts", action="store_true", help="skip Whisper (offline tests)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    modes = args.modes or cfg["modes"]

    seg_csv, tr_csv = p(cfg["paths"]["segments_csv"]), p(cfg["paths"]["transcripts_csv"])
    if not args.no_prepare:  # automate segmenting + Whisper if not done yet
        import sys
        from . import segment, transcribe
        if not seg_csv.exists():
            sys.argv = ["segment"] + (["--config", args.config] if args.config else [])
            segment.main()
        sys.argv = ["transcribe"] + (["--config", args.config] if args.config else []) + (["--dummy"] if args.dummy_transcripts else [])
        transcribe.main()
        from .sheets import push_transcripts
        push_transcripts(cfg, pd.read_csv(tr_csv))

    segs = pd.read_csv(seg_csv).merge(pd.read_csv(tr_csv)[["video_id", "seg_idx", "text"]], on=["video_id", "seg_idx"], how="left")
    segs["text"] = segs["text"].fillna("")
    if args.limit:
        segs = segs.head(args.limit)
    out_dir = p(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sink = SheetsSink(cfg)
    lock = threading.Lock()

    for mname in args.models:
        mcfg = cfg["models"][mname]
        model = get_model(mname, mcfg)
        for mode in modes:
            path = out_dir / f"{mname}_{mode}.jsonl"
            done = load_done(path)
            todo = [r for r in segs.to_dict("records") if (r["video_id"], int(r["seg_idx"])) not in done]
            print(f"[{mname} / {mode}] {len(todo)} to run, {len(done)} already done")
            if not todo:
                continue

            def work(seg):
                inputs = build_inputs(seg, mode)
                prompt = build_prompt(mode, seg["text"])
                res, err = call_with_retry(model, prompt, inputs, mode, cfg["run"]["max_retries"], cfg["run"]["retry_base_seconds"])
                rec = {k: seg.get(k) for k in ("video_id", "platform", "source_video", "segment", "type", "seg_idx", "start", "end")}
                rec.update(model=mname, mode=mode, error=err)
                if res is not None:
                    rec.update(parse_output(res.text, mode), model_id=res.model_id, raw_output=res.text, latency_s=round(res.latency_s, 3),
                               input_tokens=res.input_tokens, output_tokens=res.output_tokens)
                else:
                    rec.update(label="ERROR", valid=False, raw_output="", latency_s=None, input_tokens=None, output_tokens=None)
                return rec

            with ThreadPoolExecutor(max_workers=mcfg.get("workers", 1)) as ex, open(path, "a", encoding="utf-8") as f:
                futs = [ex.submit(work, s) for s in todo]
                for i, fu in enumerate(as_completed(futs), 1):
                    rec = fu.result()
                    with lock:
                        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                        f.flush()
                        sink.add(rec)
                    if i % 10 == 0 or i == len(todo):
                        print(f"  {i}/{len(todo)}")
    sink.flush()


if __name__ == "__main__":
    main()
