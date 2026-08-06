"""
Honest re-evaluation of the FocusLens supervised model.

`evaluation.py` reports Accuracy 0.9767 / Recall 1.0000 / ROC-AUC 1.0000. Those are real
script output but they do not measure model performance:

  1. NO TRAIN/TEST SPLIT — `x_test` is the frame the model was fitted on.
  2. DEGENERATE CLASSES — binarising self_report_focus at >=3 gives 152 positives and
     2 negatives over 154 merged windows. On the smaller frame evaluation.py actually
     scores (84 positives, 2 negatives), always predicting "focused" scores 0.9767 —
     exactly the reported accuracy. The model IS the constant classifier.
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


def scored_frame_baseline() -> dict | None:
    """Majority-class baseline on the frame `evaluation.py` actually scored.

    This matters, and getting it wrong was the original sin of this script. The
    0.9767 in benchmark_report.md was computed on evaluation.py's own frame,
    which is smaller than the merged set below because it drops rows the model
    features cannot be built from. Comparing 0.9767 against the *merged* set's
    baseline compares two different samples and produced the false claim that
    the model scored "below baseline".

    Returns None if evaluation.py cannot be imported, so this script keeps
    working on a pandas + numpy install.
    """
    try:
        from evaluation import DATA_DIR, _supervised_training_frame
    except Exception:
        return None

    df = _supervised_training_frame(
        os.path.join(DATA_DIR, "window_metrics.csv"),
        os.path.join(DATA_DIR, "self_reports.csv"),
    )
    if df.empty:
        return None

    y = (df["self_report_focus"].astype(float).clip(1, 5) >= 3).astype(int)
    return {
        "n": len(df),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "majority_class_accuracy": round(float(max(y.mean(), 1 - y.mean())), 4),
    }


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
    print("  (a model that always predicts 'focused' scores this, on THIS frame)")

    scored = scored_frame_baseline()
    print()
    print("-" * 66)
    print("LIKE-FOR-LIKE: the frame evaluation.py actually scored")
    print("-" * 66)
    if scored is None:
        print("  evaluation.py not importable; skipping. The 0.9767 in")
        print("  benchmark_report.md was NOT computed on the frame above, so do not")
        print("  compare it against that baseline.")
    else:
        print(f"  n                        : {scored['n']}  "
              f"(positives={scored['positives']}, negatives={scored['negatives']})")
        print(f"  majority-class baseline  : {scored['majority_class_accuracy']:.4f}")
        print("  reported in benchmark_report.md : 0.9767")
        delta = 0.9767 - scored["majority_class_accuracy"]
        if abs(delta) < 5e-4:
            print("  ->  the model MATCHES the constant classifier exactly.")
            print("      It is not worse than always guessing 'focused'; it IS that,")
            print("      which the confusion matrix confirms -- it never predicts")
            print("      'Fatigued' for any window.")
        else:
            print(f"  ->  {'above' if delta > 0 else 'below'} baseline by {abs(delta):.4f}")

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
        # ASCII in printed output: when stdout is a pipe rather than a console,
        # Windows encodes it as cp1252 and an em dash mangles or raises.
        print("  dataset is interpretable: accuracy, recall and ROC-AUC describe the label")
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
        # Compared against the frame evaluation.py actually scored, not against
        # the merged set above -- those are different samples.
        "scored_frame": scored,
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
