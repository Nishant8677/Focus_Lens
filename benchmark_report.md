# FocusLens Benchmark & Evaluation Report

## 1. System Measurements
| Metric | Value |
|--------|-------|
| Face Detection FPS | 54.17 |
| Processing FPS | 9.96 |
| Prediction Latency | 78.28 ms |
| Feature Extraction Latency | 2.65 ms |
| Calibration Time | 0.01 s |
| Session Startup Time | 20.61 s |

## 2. Computer Vision Metrics
| Metric | Value |
|--------|-------|
| Face Detection Success | 96.0% |
| Landmark Extr Success | 96.0% |
| Tracking Stability | 96.0% |
| Average Landmarks | 478.0 |
| Dropped Frames | 2 |

## 3. Evaluation Metrics

> **These numbers do not measure model performance. Do not cite them.**
> See [HONEST_EVALUATION.md](HONEST_EVALUATION.md) for the full diagnosis.
>
> They are genuine output of `phase1/evaluation.py`, but that script sets
> `x_test` to the same frame the model was fitted on, so a RandomForest scores
> near 1.0 by memorising it. The labels are also degenerate: the 86 windows
> scored here are **84 positives and 2 negatives**, so always predicting
> "focused" scores 84/86 = **0.9767** — exactly the accuracy below. The model
> does not beat a constant prediction; it reproduces one. Section 4's confusion
> matrix shows why: the "Fatigued" prediction column is entirely zero.
>
> The defensible figure is the window-level correlation between `focus_score`
> and self-reported focus: **−0.152**. There is no demonstrated signal. Run
> `python phase1/evaluate_honest.py` to reproduce.

| Metric | Score | |
|--------|-------|---|
| Accuracy | 0.9767 | identical to the 84/86 majority-class baseline |
| Precision | 0.9767 | equals the positive class rate |
| Recall | 1.0000 | a constant "focused" prediction also scores 1.0000 |
| F1 Score | 0.9882 | |
| ROC-AUC | 1.0000 | in-sample, on 2 negatives |

The Section 1 and 2 measurements above are unaffected — they are pipeline
throughput and tracking figures, not model quality, and they stand.

## 4. Visualizations

### Performance
![FPS Performance](phase1/plots/fps_performance.png)
![Latency](phase1/plots/latency_performance.png)
![CPU/Memory](phase1/plots/cpu_memory_usage.png)

### Model Evaluation
![Confusion Matrix](phase1/plots/confusion_matrix.png)
![ROC Curve](phase1/plots/roc_curve.png)
![Precision-Recall](phase1/plots/precision_recall.png)
