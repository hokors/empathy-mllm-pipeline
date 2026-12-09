"""Quick health check of results/: valid-label rate, dyad usage, errors, mean latency, tokens per model x mode."""
import json

import pandas as pd

from .common import load_config, p


def main():
    cfg = load_config()
    recs = []
    for f in sorted(p(cfg["paths"]["results_dir"]).glob("*.jsonl")):
        recs += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(recs)
    if df.empty:
        print("no results yet")
        return
    g = df.groupby(["model", "mode"]).agg(n=("label", "size"), valid_pct=("valid", lambda s: round(100 * s.mean(), 1)),
                                          dyad_pct=("is_dyad", lambda s: round(100 * s.fillna(False).astype(bool).mean(), 1)),
                                          modality_ok_pct=("modality_valid", lambda s: round(100 * s.fillna(False).astype(bool).mean(), 1)),
                                          errors=("error", lambda s: s.notna().sum()), mean_latency_s=("latency_s", "mean"),
                                          in_tok=("input_tokens", "sum"), out_tok=("output_tokens", "sum")).round(2)
    print(g.to_string())


if __name__ == "__main__":
    main()
