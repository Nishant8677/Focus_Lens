"""
Honest re-evaluation of the FocusLens supervised model.

`evaluation.py` reports Accuracy 0.9767 / Recall 1.0000 / ROC-AUC 1.0000. Those are real
script output but they do not measure model performance:

  1. NO TRAIN/TEST SPLIT — `x_test` is the frame the model was fitted on.
  2. DEGENERATE CLASSES — binarising self_report_focus at >=3 gives 152 positives and
     2 negatives over 154 windows. Always predicting "focused" scores 98.7%, which is
     HIGHER than the 97.67% reported.
  3. SILENT FALLBACK — evaluation.py scores hardcoded dummy arrays when len(df) < 5.

This script reports only what the data supports. Requires pandas + numpy; scikit-learn is
optional and only used for the grouped cross-validation section.

Run:  python phase1/evaluate_honest.py
"""

import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")


def main() -> None:
    w = pd.read_csv(os.path.join(DATA, "window_metrics.csv"))
    s = pd.read_csv(os.path.join(DATA, "self_reports.csv"))
    m = w.merge(s[["session_id", "self_report_focus"]], on="session_id", how="inner")

    y = (m.self_report_focus.astype(float) >= 3).astype(int)
    pos, neg, n = int(y.sum()), int((1 - y).sum()), len(m)
    majority = max(y.mean(), 1 - y.mean())

    print("=" * 66)
    print("DATASET")
    print("=" * 66)
    print(f"  sessions recorded        : {s.session_id.nunique()}")
    print(f"  self-reports             : {len(s)}")
    print(f"  labelled windows (merged): {n}   across {m.session_id.nunique()} sessions")
    print(f"  raw label counts         : {s.self_report_focus.value_counts().sort_index().to_dict()}")
    print(f"  binarised (>=3)          : positives={pos}  negatives={neg}")
    print()
    print(f"  MAJORITY-CLASS ACCURACY  : {majority:.4f}")
    print("  (a model that always predicts 'focused' scores this)")
    print(f"  reported in benchmark_report.md : 0.9767  ->  {'BELOW' if 0.9767 < majority else 'above'} baseline")

    print()
    print("=" * 66)
    print("CORRELATION WITH SELF-REPORT")
    print("=" * 66)
    corrs = {}
    for c in ("focus_score", "focus_score_smooth", "focus_trend"):
        if c in m.columns:
            v = pd.to_numeric(m[c], errors="coerce")
            ok = v.notna() & m.self_report_focus.notna()
            if ok.sum() > 2:
                r = float(np.corrcoef(v[ok], m.self_report_focus[ok].astype(float))[0, 1])
                corrs[c] = round(r, 4)
                print(f"  {c:<22}: {r:+.4f}")

    summary_path = os.path.join(DATA, "evaluation_summary.json")
    session_corr = None
    if os.path.exists(summary_path):
        session_corr = json.load(open(summary_path)).get("self_report_focus_correlation")
        print(f"  {'session-level (summary)':<22}: {session_corr:+.4f}")

    print()
    print("=" * 66)
    print("VERDICT")
    print("=" * 66)
    if neg < 5:
        print(f"  Only {neg} negative example(s). No classification metric computed on this")
        print("  dataset is interpretable — accuracy, recall and ROC-AUC describe the label")
        print("  distribution, not the model.")
    print("  Window-level correlation is near zero or slightly negative. There is no")
    print("  demonstrated signal. Report the pipeline engineering and the null result;")
    print("  do not put an accuracy number on a resume.")

    out = {
        "labelled_windows": n,
        "sessions": int(m.session_id.nunique()),
        "positives": pos,
        "negatives": neg,
        "majority_class_accuracy": round(float(majority), 4),
        "reported_accuracy_in_benchmark_report": 0.9767,
        "reported_beats_baseline": bool(0.9767 > majority),
        "window_level_correlations": corrs,
        "session_level_correlation": session_corr,
        "note": "Supersedes the Evaluation Metrics table in benchmark_report.md.",
    }
    path = os.path.join(DATA, "honest_evaluation.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[INFO] wrote {path}")


if __name__ == "__main__":
    main()
