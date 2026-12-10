"""Read the answer.txt files of a manual run (made by tools/make_manual_batches.py), check them, and write results.

Checks per chat: the reply parses as JSON, every clip of that chat is answered exactly once, no extra clip IDs,
the label is one of the 32, main_modality is an input that mode actually received.

Repairs (applied the same way to every model, and named in the 'fix' column of each row they touch):
- labels in src.labels.SYNONYMS count as that label (disappointment -> disapproval, sad -> sadness, anticipating -> anticipation);
- a misspelled main_modality key (e.g. "main_moddy") is read as main_modality;
- a 1-clip reply that is not valid JSON gives its first "label": "..." (repair_single). Empty or label-less
  replies stay MISSING: nothing is guessed.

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
from src.labels import SYNONYMS, is_dyad, level_of, normalize, normalize_modality, petal_id_of, petal_of  # noqa: E402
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


def _field(text, key_regex):
    m = re.search(r'"' + key_regex + r'"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    return m.group(1) if m else None


def repair_single(text):
    """Last resort for a 1-clip reply that is not valid JSON (e.g. the opening '[{"clip_id": "' is missing,
    markdown escapes like FB3\\_seg01): take the FIRST label / main_modality / explanation written in it.
    Nothing is guessed: if the reply names no label, the clip stays MISSING."""
    t = re.sub(r"\\([_\[\]{}])", r"\1", text).replace('""', '"')  # markdown escapes, CSV-style ""quotes""
    label = _field(t, "label")
    if label is None:
        return None
    return {"label": label, "main_modality": _field(t, r"main_mod\w*"), "explanation": _field(t, "explanation") or ""}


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
        repaired = None
        if not objs and len(expected) == 1 and raw.strip():
            repaired = repair_single(raw)
            if repaired:
                problems.append(f"{chat}: broken JSON, label {repaired['label']!r} recovered from the text")
                got[expected[0]["clip_id"].upper()] = repaired
        for r in expected:
            o = got.get(r["clip_id"].upper())
            fixes = []
            if o is not None and o is repaired:
                fixes.append("label recovered from broken JSON")
            if o is not None and "main_modality" not in o:
                key = next((k for k in o if str(k).lower().startswith("main_mod")), None)
                if key is not None:
                    o["main_modality"] = o[key]
                    fixes.append(f"modality key misspelled ({key})")
            if o is not None and re.sub(r"[^a-z]", "", str(o.get("label", "")).lower()) in SYNONYMS:
                fixes.append(f"{str(o.get('label')).strip()} counted as {normalize(o.get('label'))}")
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
                raw_output=(raw.strip() if o is repaired else json.dumps(o, ensure_ascii=False)) if o else "",
                fix="; ".join(fixes)))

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
    fx = Counter(f.split(" (")[0] for r in rows for f in r["fix"].split("; ") if f)
    print("\nfixes applied:", ", ".join(f"{k} {v}" for k, v in fx.most_common()) or "none")
    print("\nmost common labels:", ", ".join(f"{k} {v}" for k, v in Counter(r["label"] for r in rows).most_common(10)))
    print("\n" + ("PROBLEMS:\n  " + "\n  ".join(problems) if problems else "No problems found."))


if __name__ == "__main__":
    main()
