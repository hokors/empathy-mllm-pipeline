#!/usr/bin/env python3
"""
Reproducible evaluation pipeline for MLLM Empathic Computing comparison.
Reads Ground Truth + available model CSVs in manual_results/ and outputs
one CSV per comparative criterion/test into results/.
"""

import csv
import collections
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUAL_DIR = ROOT / "manual_results"
OUT_DIR = ROOT / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODES = ["T", "TA", "TV", "AV", "TAV"]

VALID_PETALS = {
    "serenity": ("joy", 1), "joy": ("joy", 2), "ecstasy": ("joy", 3),
    "acceptance": ("trust", 1), "trust": ("trust", 2), "admiration": ("trust", 3),
    "apprehension": ("fear", 1), "fear": ("fear", 2), "terror": ("fear", 3),
    "distraction": ("surprise", 1), "surprise": ("surprise", 2), "amazement": ("surprise", 3),
    "pensiveness": ("sadness", 1), "sadness": ("sadness", 2), "grief": ("sadness", 3),
    "boredom": ("disgust", 1), "disgust": ("disgust", 2), "loathing": ("disgust", 3),
    "annoyance": ("anger", 1), "anger": ("anger", 2), "rage": ("anger", 3),
    "interest": ("anticipation", 1), "anticipation": ("anticipation", 2), "vigilance": ("anticipation", 3),
}

VALID_DYADS = {
    "optimism": {"anticipation", "joy"},
    "love": {"joy", "trust"},
    "submission": {"trust", "fear"},
    "awe": {"fear", "surprise"},
    "disapproval": {"surprise", "sadness"},
    "remorse": {"sadness", "disgust"},
    "contempt": {"disgust", "anger"},
    "aggressiveness": {"anger", "anticipation"},
}

TYPO_MAP = {
    "appehension": "apprehension",
    "aggresiveness": "aggressiveness",
    "agressiveness": "aggressiveness",
    "distracted": "distraction",
    "serenity (mainly)": "serenity",
}

MODEL_FILES = [
    ("Gemini (Neon 4)", MANUAL_DIR / "gemini.csv"),
    ("Qwen (Qwen2.5-Omni-7B)", MANUAL_DIR / "qwen.csv"),
]


def label_info(lbl: str) -> dict:
    l = (lbl or "").strip().lower()
    if l in VALID_PETALS:
        p, lvl = VALID_PETALS[l]
        return {"label": l, "is_dyad": False, "petals": {p}, "petal_str": p, "level": lvl, "valid": True}
    if l in VALID_DYADS:
        ps = VALID_DYADS[l]
        return {"label": l, "is_dyad": True, "petals": ps, "petal_str": "+".join(sorted(ps)), "level": None, "valid": True}
    return {"label": l, "is_dyad": False, "petals": set(), "petal_str": "INVALID", "level": None, "valid": False}


def clean_rater(val: str):
    v = (val or "").strip().lower()
    v = TYPO_MAP.get(v, v)
    if "/" in v:
        v = v.split("/")[0].strip()
        v = TYPO_MAP.get(v, v)
    if v in VALID_PETALS or v in VALID_DYADS:
        return v
    return None


def compute_f1(y_true, y_pred):
    classes = sorted(set(y_true) | set(y_pred))
    f1s, supports = [], []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
        supports.append(tp + fn)
    macro_f1 = sum(f1s) / len(classes) if classes else 0.0
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports)) / sum(supports) if sum(supports) else 0.0
    return macro_f1, weighted_f1


def write_csv(filename: str, fieldnames: list, rows: list):
    path = OUT_DIR / filename
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_ground_truth():
    gt = {}
    raw_rows = []
    excluded_count = 0
    for prefix, fname in [
        ("FB", "annotated_dataset_facebook - annotated_dataset_facebook.csv"),
        ("TT", "annotated_dataset_tiktok - annotated_dataset_tiktok.csv"),
    ]:
        with open(MANUAL_DIR / fname, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                fl = r["final_label"].strip()
                if fl.upper() == "EXCLUDED":
                    excluded_count += 1
                    continue
                cid = f"{prefix}{r['video_id'].strip()}_{r['segment'].strip()}"
                gt[cid] = label_info(fl)
                raw_rows.append((cid, r))
    return gt, raw_rows, excluded_count


def main():
    gt, raw_gt_rows, excluded_count = load_ground_truth()
    n_gt = len(gt)

    loaded_models = []
    for name, path in MODEL_FILES:
        if path.exists():
            with open(path, newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            loaded_models.append((name, rows))

    c1_rows = []
    c2_rows = []
    c3_rows = []
    c5_rows = []
    summary_tav_rows = []
    support_rows = []
    per_clip_rows = []

    for model_name, rows in loaded_models:
        valid_rows = [r for r in rows if r["clip_id"] in gt]
        by_mode = {m: [r for r in valid_rows if r["mode"] == m] for m in MODES}
        by_clip = collections.defaultdict(dict)
        for r in valid_rows:
            by_clip[r["clip_id"]][r["mode"]] = r

        mode_petal_acc = {}
        mode_exact_acc = {}
        mode_lat_mean = {}

        # Per-mode metrics (Criteria 1, 2, 5)
        for m in MODES:
            sub = by_mode[m]
            y_true, y_pred = [], []
            valid_cnt = exact_hits = petal_hits = dyad_cnt = 0
            gaps, signed_gaps, lats = [], [], []
            lvl_counts = collections.Counter()
            main_mod_counts = collections.Counter()

            for r in sub:
                cid = r["clip_id"]
                g = gt[cid]
                p = label_info(r["label"])
                y_true.append(g["label"])
                y_pred.append(p["label"])

                if p["valid"]:
                    valid_cnt += 1
                if p["is_dyad"]:
                    dyad_cnt += 1
                elif p["valid"]:
                    lvl_counts[p["level"]] += 1

                ex = int(p["valid"] and p["label"] == g["label"])
                pt = int(p["valid"] and bool(p["petals"] & g["petals"]))
                exact_hits += ex
                petal_hits += pt

                gap_val = ""
                if p["valid"] and (not p["is_dyad"]) and (not g["is_dyad"]) and pt == 1:
                    gv = abs(p["level"] - g["level"])
                    gaps.append(gv)
                    signed_gaps.append(p["level"] - g["level"])
                    gap_val = gv

                lat_str = (r.get("latency_s_per_clip") or r.get("latency_s") or "").strip()
                if lat_str:
                    lats.append(float(lat_str))

                mm = (r.get("main_modality") or "").strip().lower()
                if mm:
                    main_mod_counts[mm] += 1

                per_clip_rows.append({
                    "model": model_name,
                    "mode": m,
                    "clip_id": cid,
                    "gt_label": g["label"],
                    "gt_petal": g["petal_str"],
                    "gt_level": g["level"] if g["level"] is not None else "N/A",
                    "pred_label": p["label"],
                    "pred_valid": p["valid"],
                    "pred_is_dyad": p["is_dyad"],
                    "pred_petal": p["petal_str"],
                    "pred_level": p["level"] if p["level"] is not None else "N/A",
                    "exact_match": ex,
                    "petal_match": pt,
                    "intensity_gap": gap_val if gap_val != "" else "N/A",
                    "main_modality": mm,
                    "latency_s_per_clip": lat_str,
                })

            n = len(sub)
            exact_acc = round(exact_hits / n * 100, 2)
            petal_acc = round(petal_hits / n * 100, 2)
            macro_f1, weighted_f1 = compute_f1(y_true, y_pred)
            mode_exact_acc[m] = exact_acc
            mode_petal_acc[m] = petal_acc

            c1_rows.append({
                "model": model_name,
                "mode": m,
                "n": n,
                "valid_count": valid_cnt,
                "format_adherence_pct": round(valid_cnt / n * 100, 2),
                "exact_matches": exact_hits,
                "exact_acc_pct": exact_acc,
                "petal_matches": petal_hits,
                "petal_acc_pct": petal_acc,
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
                "dyad_count": dyad_cnt,
                "dyad_usage_pct": round(dyad_cnt / n * 100, 2),
            })

            n_gaps = len(gaps)
            n_petals = sum(lvl_counts.values())
            c2_rows.append({
                "model": model_name,
                "mode": m,
                "matched_petal_n": n_gaps,
                "avg_intensity_gap": round(statistics.mean(gaps), 3) if n_gaps else "N/A",
                "signed_mean_gap": round(statistics.mean(signed_gaps), 3) if n_gaps else "N/A",
                "exact_level_match_pct": round(sum(1 for x in gaps if x == 0) / n_gaps * 100, 2) if n_gaps else "N/A",
                "off_by_1_pct": round(sum(1 for x in gaps if x == 1) / n_gaps * 100, 2) if n_gaps else "N/A",
                "off_by_2_pct": round(sum(1 for x in gaps if x == 2) / n_gaps * 100, 2) if n_gaps else "N/A",
                "pred_L1_pct": round(lvl_counts[1] / n_petals * 100, 2) if n_petals else 0.0,
                "pred_L2_pct": round(lvl_counts[2] / n_petals * 100, 2) if n_petals else 0.0,
                "pred_L3_pct": round(lvl_counts[3] / n_petals * 100, 2) if n_petals else 0.0,
            })

            mean_lat = statistics.mean(lats) if lats else None
            mode_lat_mean[m] = mean_lat
            c5_rows.append({
                "model": model_name,
                "mode": m,
                "n": len(lats),
                "mean_latency_s": round(mean_lat, 3) if mean_lat is not None else "N/A",
                "median_latency_s": round(statistics.median(lats), 3) if lats else "N/A",
                "std_latency_s": round(statistics.stdev(lats), 3) if len(lats) > 1 else "N/A",
                "min_latency_s": round(min(lats), 3) if lats else "N/A",
                "max_latency_s": round(max(lats), 3) if lats else "N/A",
                "overhead_vs_T_pct": "",  # filled below
            })

            if m == "TAV":
                summary_tav_rows.append({
                    "model": model_name,
                    "n": n,
                    "format_adherence_pct": round(valid_cnt / n * 100, 2),
                    "exact_acc_pct": exact_acc,
                    "petal_acc_pct": petal_acc,
                    "macro_f1": round(macro_f1, 4),
                    "avg_intensity_gap": round(statistics.mean(gaps), 3) if n_gaps else "N/A",
                    "intensity_gap_n": n_gaps,
                    "dyad_usage_pct": round(dyad_cnt / n * 100, 2),
                    "avg_latency_s": round(mean_lat, 3) if mean_lat is not None else "N/A",
                })

            support_rows.append({
                "model": model_name,
                "mode": m,
                "n": n,
                "main_text_pct": round(main_mod_counts["text"] / n * 100, 2),
                "main_audio_pct": round(main_mod_counts["audio"] / n * 100, 2),
                "main_video_pct": round(main_mod_counts["video"] / n * 100, 2),
                "unique_valid_labels_in_mode": len({label_info(r["label"])["label"] for r in sub if label_info(r["label"])["valid"]}),
                "label_flip_from_T_pct": round(sum(1 for cid in gt if by_clip[cid][m]["label"] != by_clip[cid]["T"]["label"]) / n_gt * 100, 2) if m != "T" else 0.0,
                "petal_flip_from_T_pct": round(sum(1 for cid in gt if not (label_info(by_clip[cid][m]["label"])["petals"] & label_info(by_clip[cid]["T"]["label"])["petals"])) / n_gt * 100, 2) if m != "T" else 0.0,
            })

        # Fill overhead_vs_T_pct and ALL row for Criterion 5
        t_lat = mode_lat_mean.get("T")
        for row in c5_rows:
            if row["model"] == model_name and row["mean_latency_s"] != "N/A" and t_lat:
                row["overhead_vs_T_pct"] = round((row["mean_latency_s"] - t_lat) / t_lat * 100, 2)
        all_lats = [
            float((r.get("latency_s_per_clip") or r.get("latency_s") or "").strip())
            for r in valid_rows
            if (r.get("latency_s_per_clip") or r.get("latency_s") or "").strip()
        ]
        c5_rows.append({
            "model": model_name,
            "mode": "ALL",
            "n": len(all_lats),
            "mean_latency_s": round(statistics.mean(all_lats), 3) if all_lats else "N/A",
            "median_latency_s": round(statistics.median(all_lats), 3) if all_lats else "N/A",
            "std_latency_s": round(statistics.stdev(all_lats), 3) if len(all_lats) > 1 else "N/A",
            "min_latency_s": round(min(all_lats), 3) if all_lats else "N/A",
            "max_latency_s": round(max(all_lats), 3) if all_lats else "N/A",
            "overhead_vs_T_pct": "",
        })

        # Criterion 3: Modality Ablation
        c3_rows.append({
            "model": model_name,
            "T_petal_acc_pct": mode_petal_acc["T"],
            "TA_petal_acc_pct": mode_petal_acc["TA"],
            "TV_petal_acc_pct": mode_petal_acc["TV"],
            "AV_petal_acc_pct": mode_petal_acc["AV"],
            "TAV_petal_acc_pct": mode_petal_acc["TAV"],
            "fusion_gain_TAV_minus_T_pp": round(mode_petal_acc["TAV"] - mode_petal_acc["T"], 2),
            "audio_gain_TA_minus_T_pp": round(mode_petal_acc["TA"] - mode_petal_acc["T"], 2),
            "video_gain_TV_minus_T_pp": round(mode_petal_acc["TV"] - mode_petal_acc["T"], 2),
            "transcript_lift_TAV_minus_AV_pp": round(mode_petal_acc["TAV"] - mode_petal_acc["AV"], 2),
            "T_exact_acc_pct": mode_exact_acc["T"],
            "TA_exact_acc_pct": mode_exact_acc["TA"],
            "TV_exact_acc_pct": mode_exact_acc["TV"],
            "AV_exact_acc_pct": mode_exact_acc["AV"],
            "TAV_exact_acc_pct": mode_exact_acc["TAV"],
            "exact_fusion_gain_TAV_minus_T_pp": round(mode_exact_acc["TAV"] - mode_exact_acc["T"], 2),
        })

    # Ground Truth & IAA CSV
    raters = ["Enzo_label", "Karl_label", "Hayden_label", "Ryan_label", "Dustine_label"]
    exact_matrix = []
    exact_pair_ag, petal_pair_ag = [], []
    rater_exact = collections.Counter()
    rater_petal = collections.Counter()

    for cid, r in raw_gt_rows:
        g = gt[cid]
        cleaned = []
        for k in raters:
            c = clean_rater(r[k])
            if c is not None:
                cleaned.append(c)
                if c == g["label"]:
                    rater_exact[k] += 1
                if label_info(c)["petals"] & g["petals"]:
                    rater_petal[k] += 1
        if len(cleaned) == 5:
            exact_matrix.append(cleaned)
        pairs = ex_a = pt_a = 0
        for i in range(len(cleaned)):
            for j in range(i + 1, len(cleaned)):
                pairs += 1
                if cleaned[i] == cleaned[j]:
                    ex_a += 1
                if label_info(cleaned[i])["petals"] & label_info(cleaned[j])["petals"]:
                    pt_a += 1
        if pairs:
            exact_pair_ag.append(ex_a / pairs)
            petal_pair_ag.append(pt_a / pairs)

    N_iaa = len(exact_matrix)
    n_raters = 5
    cat_counts = collections.Counter(c for row in exact_matrix for c in row)
    p_j = {c: cnt / (N_iaa * n_raters) for c, cnt in cat_counts.items()}
    P_e = sum(p ** 2 for p in p_j.values())
    P_bar = sum(
        (sum(cnt ** 2 for cnt in collections.Counter(row).values()) - n_raters) / (n_raters * (n_raters - 1))
        for row in exact_matrix
    ) / N_iaa
    fleiss_k = (P_bar - P_e) / (1 - P_e)

    gt_dyads = sum(1 for v in gt.values() if v["is_dyad"])
    gt_lvls = collections.Counter(v["level"] for v in gt.values() if not v["is_dyad"])
    iaa_rows = [
        {"metric": "valid_clips_n", "value": n_gt},
        {"metric": "excluded_clips_n", "value": excluded_count},
        {"metric": "gt_unique_labels_out_of_32", "value": len({v["label"] for v in gt.values()})},
        {"metric": "gt_dyad_count", "value": gt_dyads},
        {"metric": "gt_dyad_pct", "value": round(gt_dyads / n_gt * 100, 2)},
        {"metric": "gt_petal_L1_count", "value": gt_lvls[1]},
        {"metric": "gt_petal_L2_count", "value": gt_lvls[2]},
        {"metric": "gt_petal_L3_count", "value": gt_lvls[3]},
        {"metric": "fleiss_kappa_5_raters_32_labels", "value": round(fleiss_k, 4)},
        {"metric": "fleiss_kappa_n_clips", "value": N_iaa},
        {"metric": "mean_pairwise_exact_agreement_pct", "value": round(statistics.mean(exact_pair_ag) * 100, 2)},
        {"metric": "mean_pairwise_petal_agreement_pct", "value": round(statistics.mean(petal_pair_ag) * 100, 2)},
    ]
    for k in raters:
        iaa_rows.append({"metric": f"{k}_vs_consensus_exact_pct", "value": round(rater_exact[k] / n_gt * 100, 2)})
        iaa_rows.append({"metric": f"{k}_vs_consensus_petal_pct", "value": round(rater_petal[k] / n_gt * 100, 2)})

    # Per-emotion label distribution (GT vs models on TAV + ALL modes)
    all_plutchik = list(VALID_PETALS.keys()) + list(VALID_DYADS.keys())
    gt_counts = collections.Counter(v["label"] for v in gt.values())
    tav_counts = {}
    all_counts = {}
    for model_name, rows in loaded_models:
        valid_rows = [r for r in rows if r["clip_id"] in gt]
        tav_counts[model_name] = collections.Counter(label_info(r["label"])["label"] for r in valid_rows if r["mode"] == "TAV")
        all_counts[model_name] = collections.Counter(label_info(r["label"])["label"] for r in valid_rows)

    extra_labels = sorted(
        (set().union(*(c.keys() for c in tav_counts.values())) | set().union(*(c.keys() for c in all_counts.values())))
        - set(all_plutchik)
    )
    ordered_labels = sorted(all_plutchik, key=lambda l: (-gt_counts[l], l)) + extra_labels
    dist_rows = []
    for lbl in ordered_labels:
        info = label_info(lbl)
        row = {
            "label": lbl,
            "type": "dyad" if info["is_dyad"] else ("petal" if info["valid"] else "invalid"),
            "petal": info["petal_str"],
            "level": info["level"] if info["level"] is not None else "N/A",
            "gt_count": gt_counts[lbl],
            "gt_pct": round(gt_counts[lbl] / n_gt * 100, 2),
        }
        for model_name, _ in loaded_models:
            key = model_name.split(" (")[0].lower()
            row[f"{key}_TAV_count"] = tav_counts[model_name][lbl]
            row[f"{key}_ALL_count"] = all_counts[model_name][lbl]
        dist_rows.append(row)

    # Write all CSVs
    outputs = [
        write_csv("01_criterion1_discrete_classification.csv", list(c1_rows[0].keys()), c1_rows),
        write_csv("02_criterion2_intensity_sensitivity.csv", list(c2_rows[0].keys()), c2_rows),
        write_csv("03_criterion3_modality_ablation.csv", list(c3_rows[0].keys()), c3_rows),
        write_csv("05_criterion5_inference_efficiency.csv", list(c5_rows[0].keys()), c5_rows),
        write_csv("06_summary_table_TAV.csv", list(summary_tav_rows[0].keys()), summary_tav_rows),
        write_csv("07_supporting_modality_reliance_and_flips.csv", list(support_rows[0].keys()), support_rows),
        write_csv("08_ground_truth_and_iaa.csv", ["metric", "value"], iaa_rows),
        write_csv("09_per_clip_scored_all_models.csv", list(per_clip_rows[0].keys()), per_clip_rows),
        write_csv("10_emotion_label_distribution.csv", list(dist_rows[0].keys()), dist_rows),
    ]

    print(f"Evaluated {len(loaded_models)} models on n={n_gt} valid GT clips.")
    for p in outputs:
        print(f"  Wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
