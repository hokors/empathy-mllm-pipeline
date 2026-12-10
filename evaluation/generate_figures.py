#!/usr/bin/env python3
"""
Zero-dependency publication figure generator for MLLM Empathic Computing study.
Reads CSVs from evaluation/ and outputs SVG + PNG (via macOS qlmanage) into evaluation/figures/.
Automatically adapts when GPT-6 Instant (or additional models) are added to the CSVs.
"""

import csv
import html
import shutil
import subprocess
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
FIG_DIR = EVAL_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODES = ["T", "TA", "TV", "AV", "TAV"]

# Colorblind-safe academic palette
MODEL_COLORS = [
    "#2563EB",  # Blue (Gemini)
    "#EA580C",  # Orange (Qwen)
    "#059669",  # Emerald (GPT)
    "#7C3AED",  # Purple (extra)
]
INTENSITY_COLORS = {
    "L1": "#60A5FA",  # Mild (Light Blue)
    "L2": "#2563EB",  # Moderate (Medium Blue)
    "L3": "#1E3A8A",  # Intense (Dark Navy)
}
MODALITY_COLORS = {
    "text": "#2563EB",
    "audio": "#F59E0B",
    "video": "#10B981",
}


def read_csv(name: str):
    with open(EVAL_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def esc(s) -> str:
    return html.escape(str(s))


def save_svg_and_png(svg_text: str, stem: str, width: int, height: int):
    svg_path = FIG_DIR / f"{stem}.svg"
    svg_path.write_text(svg_text, encoding="utf-8")
    png_path = FIG_DIR / f"{stem}.png"
    # Render crisp high-res PNG using macOS qlmanage if available
    if shutil.which("qlmanage"):
        subprocess.run(
            ["qlmanage", "-t", "-s", "1800", "-o", str(FIG_DIR), str(svg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        ql_out = FIG_DIR / f"{stem}.svg.png"
        if ql_out.exists():
            ql_out.replace(png_path)
            # Crop square QuickLook canvas tightly to the SVG aspect ratio
            if shutil.which("sips"):
                crop_h = int(round(1800 * (height / 800.0))) + 24
                subprocess.run(
                    ["sips", "--cropOffset", "1", "1", "-c", str(crop_h), "1750", str(png_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
    return svg_path, png_path


def make_fig1_modality_ablation():
    """Grouped bar chart: Petal/Group Match Accuracy (%) across T, TA, TV, AV, TAV."""
    rows = read_csv("03_criterion3_modality_ablation.csv")
    n_models = len(rows)

    W, H = 760, 440
    ml, mr, mt, mb = 64, 24, 72, 82
    pw, ph = W - ml - mr, H - mt - mb

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #111827; }'
        '.title { font-size: 15.5px; font-weight: 700; }'
        '.subtitle { font-size: 11px; fill: #4B5563; }'
        '.axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }'
        '.tick { font-size: 10.5px; fill: #4B5563; }'
        '.val { font-size: 10px; font-weight: 700; }'
        '.legend { font-size: 10.5px; font-weight: 600; }'
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="{ml}" y="28" class="title">Figure 1. Modality Ablation: Petal/Group Match Accuracy Across 5 Modes</text>',
        f'<text x="{ml}" y="46" class="subtitle">Evaluated on n = 69 valid Philippine political vox-pop clips (32-label Plutchik taxonomy with dyad overlap)</text>',
    ]

    for pct in range(0, 101, 20):
        y = mt + ph - (pct / 100.0) * ph
        stroke = "#9CA3AF" if pct == 0 else "#E5E7EB"
        sw = "1.2" if pct == 0 else "1"
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{ml - 8}" y="{y + 3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')

    lines.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 18 {mt + ph / 2:.1f})">Petal / Group Match Accuracy (%)</text>'
    )

    group_w = pw / len(MODES)
    bar_area = group_w * 0.72
    bar_w = bar_area / max(n_models, 1)
    gap = 4

    for gi, m in enumerate(MODES):
        gx = ml + gi * group_w + (group_w - bar_area) / 2
        for mi, r in enumerate(rows):
            val = float(r[f"{m}_petal_acc_pct"])
            bh = (val / 100.0) * ph
            bx = gx + mi * bar_w + gap / 2
            bw = bar_w - gap
            by = mt + ph - bh
            color = MODEL_COLORS[mi % len(MODEL_COLORS)]
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lines.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val" fill="{color}">{val:.1f}%</text>')
        cx = ml + gi * group_w + group_w / 2
        lines.append(f'<text x="{cx:.1f}" y="{mt + ph + 20}" text-anchor="middle" class="axis-label">{m}</text>')

    lines.append(f'<text x="{ml + pw / 2:.1f}" y="{H - 38}" text-anchor="middle" class="axis-label">Input Modality Configuration</text>')

    lx = ml
    ly = H - 14
    for mi, r in enumerate(rows):
        color = MODEL_COLORS[mi % len(MODEL_COLORS)]
        gain = float(r["fusion_gain_TAV_minus_T_pp"])
        short_m = r["model"].split(" (")[0]
        label = f"{short_m} (TAV − T: {gain:+.1f} pp)"
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 16}" y="{ly}" class="legend">{esc(label)}</text>')
        lx += 225

    lines.append("</svg>")
    return save_svg_and_png("\n".join(lines), "fig1_modality_ablation", W, H)


def make_fig2_intensity_distribution():
    """100% stacked horizontal bar chart: Intensity Levels (L1/L2/L3) for Ground Truth vs Models on TAV."""
    iaa = {r["metric"]: float(r["value"]) for r in read_csv("08_ground_truth_and_iaa.csv")}
    c2 = [r for r in read_csv("02_criterion2_intensity_sensitivity.csv") if r["mode"] == "TAV"]

    gt_l1, gt_l2, gt_l3 = iaa["gt_petal_L1_count"], iaa["gt_petal_L2_count"], iaa["gt_petal_L3_count"]
    gt_tot = gt_l1 + gt_l2 + gt_l3

    bars = [
        ("Ground Truth", gt_l1 / gt_tot * 100, gt_l2 / gt_tot * 100, gt_l3 / gt_tot * 100, f"n = {int(gt_tot)} petals"),
    ]
    for r in c2:
        bars.append((
            r["model"].split(" (")[0],
            float(r["pred_L1_pct"]),
            float(r["pred_L2_pct"]),
            float(r["pred_L3_pct"]),
            f"Gap = {r['avg_intensity_gap']} (n={r['matched_petal_n']})",
        ))

    W = 760
    row_h = 54
    mt, mb, ml, mr = 74, 62, 118, 138
    H = mt + mb + len(bars) * row_h
    pw = W - ml - mr

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #111827; }'
        '.title { font-size: 15.5px; font-weight: 700; }'
        '.subtitle { font-size: 11px; fill: #4B5563; }'
        '.row-lbl { font-size: 12px; font-weight: 600; fill: #1F2937; }'
        '.note { font-size: 10.5px; fill: #4B5563; }'
        '.seg { font-size: 11px; font-weight: 700; fill: #FFFFFF; }'
        '.tick { font-size: 10.5px; fill: #6B7280; }'
        '.legend { font-size: 11px; font-weight: 600; }'
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="24" y="28" class="title">Figure 2. Fine-Grained Intensity Level Distribution (Full Multimodal TAV)</text>',
        f'<text x="24" y="46" class="subtitle">Share of 24-petal predictions across Plutchik intensity rings (Level 1 Mild, Level 2 Moderate, Level 3 Intense)</text>',
    ]

    for pct in range(0, 101, 25):
        x = ml + (pct / 100.0) * pw
        lines.append(f'<line x1="{x:.1f}" y1="{mt - 8}" x2="{x:.1f}" y2="{H - mb + 4}" stroke="#E5E7EB" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{H - mb + 20}" text-anchor="middle" class="tick">{pct}%</text>')

    bar_h = 30
    for i, (label, l1, l2, l3, note) in enumerate(bars):
        y = mt + i * row_h + (row_h - bar_h) / 2
        lines.append(f'<text x="{ml - 10}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="end" class="row-lbl">{esc(label)}</text>')
        x_cur = ml
        for key, pct in [("L1", l1), ("L2", l2), ("L3", l3)]:
            sw = (pct / 100.0) * pw
            if sw > 0.5:
                lines.append(f'<rect x="{x_cur:.1f}" y="{y:.1f}" width="{sw:.1f}" height="{bar_h}" fill="{INTENSITY_COLORS[key]}"/>')
                if pct >= 8.0:
                    lines.append(f'<text x="{x_cur + sw / 2:.1f}" y="{y + bar_h / 2 + 4:.1f}" text-anchor="middle" class="seg">{pct:.1f}%</text>')
            x_cur += sw
        lines.append(f'<rect x="{ml}" y="{y:.1f}" width="{pw}" height="{bar_h}" fill="none" stroke="#D1D5DB" stroke-width="1"/>')
        lines.append(f'<text x="{ml + pw + 10}" y="{y + bar_h / 2 + 4:.1f}" class="note">{esc(note)}</text>')

    lx = ml
    ly = H - 16
    for key, text in [("L1", "Level 1 (Mild)"), ("L2", "Level 2 (Moderate)"), ("L3", "Level 3 (Intense)")]:
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="11" rx="2" fill="{INTENSITY_COLORS[key]}"/>')
        lines.append(f'<text x="{lx + 17}" y="{ly}" class="legend">{text}</text>')
        lx += 150

    lines.append("</svg>")
    return save_svg_and_png("\n".join(lines), "fig2_intensity_distribution", W, H)


def make_fig3_reliance_and_latency():
    """Two-panel figure: (A) TAV main_modality reliance %, (B) Mean latency across 5 modes."""
    sup = [r for r in read_csv("07_supporting_modality_reliance_and_flips.csv") if r["mode"] == "TAV"]
    lat_rows = [r for r in read_csv("05_criterion5_inference_efficiency.csv") if r["mode"] in MODES]

    models = [r["model"] for r in sup]
    lat_by_model = {m: {} for m in models}
    max_lat = 1.0
    for r in lat_rows:
        if r["mean_latency_s"] != "N/A":
            v = float(r["mean_latency_s"])
            lat_by_model[r["model"]][r["mode"]] = v
            max_lat = max(max_lat, v)
    y_max = int(max_lat) + 2

    W, H = 760, 410
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; fill: #111827; }'
        '.title { font-size: 15px; font-weight: 700; }'
        '.panel-title { font-size: 12px; font-weight: 700; fill: #1F2937; }'
        '.axis-label { font-size: 11px; font-weight: 600; fill: #374151; }'
        '.tick { font-size: 10px; fill: #4B5563; }'
        '.val { font-size: 9.5px; font-weight: 700; }'
        '.seg { font-size: 10px; font-weight: 700; fill: #FFFFFF; }'
        '.legend { font-size: 10.5px; font-weight: 600; }'
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<text x="24" y="28" class="title">Figure 3. Modality Reliance (TAV) and Inference Latency Across Input Modes</text>',
    ]

    # --- Panel A (Left): Stacked bar of main_modality in TAV ---
    ax, ay, aw, ah = 54, 78, 280, 245
    lines.append(f'<text x="{ax}" y="58" class="panel-title">(A) Primary Modality in TAV (%)</text>')
    for pct in range(0, 101, 25):
        y = ay + ah - (pct / 100.0) * ah
        lines.append(f'<line x1="{ax}" y1="{y:.1f}" x2="{ax + aw}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        lines.append(f'<text x="{ax - 6}" y="{y + 3.5:.1f}" text-anchor="end" class="tick">{pct}%</text>')

    slot_w = aw / max(len(sup), 1)
    bw = min(72, slot_w * 0.54)
    for i, r in enumerate(sup):
        bx = ax + i * slot_w + (slot_w - bw) / 2
        y_cur = ay + ah
        for mk in ["text", "audio", "video"]:
            pct = float(r[f"main_{mk}_pct"])
            sh = (pct / 100.0) * ah
            if sh > 0.5:
                y_cur -= sh
                lines.append(f'<rect x="{bx:.1f}" y="{y_cur:.1f}" width="{bw:.1f}" height="{sh:.1f}" fill="{MODALITY_COLORS[mk]}"/>')
                if pct >= 8.0:
                    lines.append(f'<text x="{bx + bw / 2:.1f}" y="{y_cur + sh / 2 + 3.5:.1f}" text-anchor="middle" class="seg">{pct:.1f}%</text>')
        short_name = r["model"].split(" (")[0]
        lines.append(f'<text x="{bx + bw / 2:.1f}" y="{ay + ah + 18}" text-anchor="middle" class="axis-label">{esc(short_name)}</text>')

    lx = ax
    for mk, lbl in [("text", "Text"), ("audio", "Audio"), ("video", "Video")]:
        lines.append(f'<rect x="{lx}" y="{H - 30}" width="11" height="11" rx="2" fill="{MODALITY_COLORS[mk]}"/>')
        lines.append(f'<text x="{lx + 15}" y="{H - 21}" class="legend">{lbl}</text>')
        lx += 78

    # --- Panel B (Right): Line chart of mean latency across modes ---
    bx0, by0, bw0, bh0 = 408, 78, 324, 245
    lines.append(f'<text x="{bx0}" y="58" class="panel-title">(B) Mean Inference Latency (s/clip)</text>')
    step = 2 if y_max <= 12 else 5
    for v in range(0, y_max + 1, step):
        y = by0 + bh0 - (v / y_max) * bh0
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw0}" y2="{y:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        lines.append(f'<text x="{bx0 - 6}" y="{y + 3.5:.1f}" text-anchor="end" class="tick">{v}s</text>')

    xs = [bx0 + 22 + i * ((bw0 - 44) / (len(MODES) - 1)) for i in range(len(MODES))]
    for x, m in zip(xs, MODES):
        lines.append(f'<text x="{x:.1f}" y="{by0 + bh0 + 18}" text-anchor="middle" class="axis-label">{m}</text>')

    for mi, mname in enumerate(models):
        color = MODEL_COLORS[mi % len(MODEL_COLORS)]
        pts = []
        for x, m in zip(xs, MODES):
            if m in lat_by_model[mname]:
                v = lat_by_model[mname][m]
                y = by0 + bh0 - (v / y_max) * bh0
                pts.append((x, y, v))
        if len(pts) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
        for x, y, v in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="#FFFFFF" stroke-width="1.3"/>')
            lines.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" class="val" fill="{color}">{v:.2f}s</text>')

    lx = bx0
    for mi, mname in enumerate(models):
        color = MODEL_COLORS[mi % len(MODEL_COLORS)]
        short_name = mname.split(" (")[0]
        lines.append(f'<rect x="{lx}" y="{H - 30}" width="11" height="11" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 15}" y="{H - 21}" class="legend">{esc(short_name)}</text>')
        lx += 100

    lines.append("</svg>")
    return save_svg_and_png("\n".join(lines), "fig3_modality_reliance_and_latency", W, H)


def main():
    outputs = [
        make_fig1_modality_ablation(),
        make_fig2_intensity_distribution(),
        make_fig3_reliance_and_latency(),
    ]
    for svg_p, png_p in outputs:
        print(f"Generated: {svg_p.relative_to(EVAL_DIR.parent)}  &  {png_p.relative_to(EVAL_DIR.parent)}")


if __name__ == "__main__":
    main()
