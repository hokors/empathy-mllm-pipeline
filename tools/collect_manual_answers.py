"""Read the answer.txt files of a manual run (made by tools/make_manual_batches.py), check them, and write results.

Checks per chat: the reply parses as JSON, every clip of that chat is answered exactly once, no extra clip IDs,
the label is one of the 32, main_modality is an input that mode actually received.

Writes <runs>/results.csv (one row per clip x mode, same columns as the pipeline's results) and prints a report.

  .venv\\Scripts\\python -I tools\\collect_manual_answers.py --runs D:\\projects\\empathy\\manual_runs\\gemini --model gemini
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labels import is_dyad, level_of, normalize, normalize_modality, petal_id_of, petal_of  # noqa: E402
from src.prompts import allowed_modalities  # noqa: E402

SMART = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"}


def extract_objects(text):
    """All JSON objects with a clip_id in the reply (handles code fences, several arrays after 'continue', stray text)."""
    for a, b in SMART.items():
        text = text.replace(a, b) if a in '\u201c\u201d' else text
    text = re.sub(r"```(?:json)?", "", text)
    objs, dec, i = [], json.JSONDecoder(), 0
    while i < len(text):
        if text[i] in "[{":
            try:
                val, end = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                i += 1
                continue
            items = val if isinstance(val, list) else [val]
            got = [o for o in items if isinstance(o, dict) and "clip_id" in o]
            if got:
                objs += got
                i = end
                continue
        i += 1
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", required=True, help="name for the model column, e.g. gemini")
    ap.add_argument("--model-id", default="", help='as in the app picker, e.g. "4 Neon, thinking Low"')
    args = ap.parse_args()
    runs = Path(args.runs)
    with open(runs / "run_sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    by_chat = {}
    for r in sheet:
        by_chat.setdefault(r["chat"], []).append(r)

    rows, problems = [], []
    for chat, expected in by_chat.items():
        mode = expected[0]["mode"]
        raw = (runs / chat / "answer.txt").read_text(encoding="utf-8-sig")
        if not raw.strip():
            problems.append(f"{chat}: answer.txt is empty")
        objs = extract_objects(raw)
        if raw.strip() and not objs:
            problems.append(f"{chat}: could not read any JSON answers")
        got = {}
        for o in objs:
            cid = str(o.get("clip_id", "")).strip().upper()
            if cid in got:
                problems.append(f"{chat}: {cid} answered twice (kept the first)")
                continue
            got[cid] = o
        want = [r["clip_id"].upper() for r in expected]
        extra = sorted(set(got) - set(want))
        if extra:
            problems.append(f"{chat}: unexpected clip IDs {extra}")
        if [c for c in got if c in want] != [c for c in want if c in got]:
            problems.append(f"{chat}: answers are not in the listed order (matched by clip_id, so this is OK)")
        for r in expected:
            o = got.get(r["clip_id"].upper())
            label = normalize(o.get("label")) if o else None
            modality = normalize_modality(o.get("main_modality")) if o else None
            if o is None:
                problems.append(f"{chat}: {r['clip_id']} MISSING")
            elif label is None:
                problems.append(f"{chat}: {r['clip_id']} label {o.get('label')!r} is not one of the 32")
            if o is not None and modality not in allowed_modalities(mode):
                problems.append(f"{chat}: {r['clip_id']} main_modality {o.get('main_modality')!r} not allowed in {mode}")
            rows.append(dict(
                video_id=f"{'fb' if r['platform'] == 'Facebook' else 'tt'}{r['source_video']}", platform=r["platform"],
                source_video=r["source_video"], segment=r["segment"], clip_id=r["clip_id"], chat=chat,
                model=args.model, model_id=args.model_id, mode=mode,
                label=label or ("MISSING" if o is None else "INVALID"), is_dyad=is_dyad(label),
                petal_id=petal_id_of(label), petal=petal_of(label), level=level_of(label),
                main_modality=modality or ("" if o is None else "INVALID"),
                modality_valid=modality in allowed_modalities(mode), valid=label is not None,
                explanation=str(o.get("explanation", "")).strip() if o else "",
                raw_output=json.dumps(o, ensure_ascii=False) if o else ""))

    out = runs / "results.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} clip-runs from {len(by_chat)} chats -> {out}\n")
    print("mode   answered  valid_label  modality_ok  dyads")
    for mode in ["T", "TA", "TV", "AV", "TAV"]:
        m = [r for r in rows if r["mode"] == mode]
        if m:
            print(f"{mode:5} {sum(r['label'] != 'MISSING' for r in m):5}/{len(m)}  {sum(r['valid'] for r in m):8}"
                  f"  {sum(r['modality_valid'] for r in m):10}  {sum(r['is_dyad'] for r in m):6}")
    print("\nmost common labels:", ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common(10)))
    print("\n" + ("PROBLEMS:\n  " + "\n  ".join(problems) if problems else "No problems found."))


if __name__ == "__main__":
    main()
