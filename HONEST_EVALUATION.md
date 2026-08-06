# Honest evaluation

This supersedes the "Evaluation Metrics" table in `benchmark_report.md`. Those figures
(Accuracy 0.9767, Recall 1.0000, F1 0.9882, ROC-AUC 1.0000) are genuine script output,
but they do not measure model performance. This document explains why, and reports what
the data actually supports.

Reproduce with `python phase1/evaluate_honest.py`.

## The dataset

| | |
|---|---|
| Sessions recorded | 27 |
| Self-reports collected | 34 (one per session, 26 sessions matched) |
| Labelled feature windows after merge | 154 |
| Raw label distribution (1–5 scale) | `{2: 1, 3: 6, 4: 18, 5: 9}` |

## Why the reported metrics are not usable

**1. The binary task is degenerate.** Labels are binarised at `self_report_focus >= 3`.
That yields **152 positives and 2 negatives** across the 154 merged windows.

`phase1/evaluation.py` does not score all 154. It drops rows the model features cannot
be built from and scores **86 windows — 84 positives and 2 negatives**. The comparison
has to be made on that frame, or it compares two different samples:

| | Merged frame | Frame `evaluation.py` scores |
|---|---|---|
| n | 154 | 86 |
| positives / negatives | 152 / 2 | 84 / 2 |
| always-predict-"focused" | 0.9870 | **0.9767** |
| reported accuracy | — | **0.9767** |

> **The model scores exactly the majority-class baseline: 84/86 = 0.9767.**

It is not slightly worse than a constant prediction — it *is* one. The committed
confusion matrix (`phase1/plots/confusion_matrix.png`) shows this directly: the
"Fatigued" prediction column is entirely zero. The model never once predicts fatigue,
so it gets all 84 focused windows right and both fatigued windows wrong. Recall of
1.0000 and ROC-AUC of 1.0000 follow mechanically from that, and are artifacts of
having two negative examples rather than evidence of discrimination.

An earlier version of this document compared the 0.9767 against the merged frame's
0.9870 and concluded the model was "worse than a constant prediction." That was the
same class of error it was written to expose — a number carried across two different
sample sets. The corrected statement is stronger, not weaker.

**2. There is no train/test split.** In `phase1/evaluation.py`,
`x_test = df[SUPERVISED_MODEL_FEATURES]` is the same frame the model was fitted on. A
RandomForest memorises its training data, so in-sample scores near 1.0 are the expected
result regardless of whether the model learned anything.

**3. A silent fallback path exists.** If `len(df) < 5`, `evaluation.py` evaluates
hardcoded dummy arrays and reports them as results. It did not fire for these numbers,
but any future run on sparse data would produce fabricated output without warning.

## What the data actually shows

Correlation between the model's predicted focus score and self-reported focus:

| Measure | Value |
|---|---|
| Window-level, `focus_score` vs `self_report_focus` | **-0.152** |
| Window-level, `focus_score_smooth` | -0.157 |
| Window-level, `focus_trend` | -0.036 |
| Session-level (`evaluation_summary.json`) | +0.059 |

At the window level the predicted score is **slightly negatively correlated** with what
the user reported. At session level it is near zero. By either measure there is **no
demonstrated signal**.

## Diagnosis

The bottleneck is the **labelling protocol**, not the feature set or the model.

One self-report per session, on a 1–5 scale, collected after the fact, produced 34 labels
of which 33 were ≥3. Users rated themselves as focused almost every time. That leaves
essentially no variance for a supervised model to learn from, and no negative class to
evaluate against.

The computer-vision pipeline itself works: 478 landmarks per frame, 54.17 FPS face
detection, 9.96 FPS processing, 2.65 ms feature extraction, 96% tracking stability, 2
dropped frames. Those measurements are in `benchmark_report.md` and are sound.

## What would need to change

- **Denser labels** — periodic in-session prompts rather than one retrospective rating.
- **A label scheme with real variance** — forced-choice or comparative judgements, or an
  external task-performance proxy instead of self-report.
- **Grouped train/test splits by session**, so windows from one session cannot appear on
  both sides.
- **Report balanced accuracy against a majority-class baseline**, never raw accuracy on
  an imbalanced set.

## Summary

A working real-time CV pipeline, a null result on the modelling question, and a clear
diagnosis of why. The honest claim is the pipeline engineering and the negative finding —
not an accuracy number.
