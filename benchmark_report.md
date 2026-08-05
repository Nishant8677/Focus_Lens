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
| Metric | Score |
|--------|-------|
| Accuracy | 0.9767 |
| Precision | 0.9767 |
| Recall | 1.0000 |
| F1 Score | 0.9882 |
| ROC-AUC | 1.0000 |

## 4. Visualizations

### Performance
![FPS Performance](phase1/plots/fps_performance.png)
![Latency](phase1/plots/latency_performance.png)
![CPU/Memory](phase1/plots/cpu_memory_usage.png)

### Model Evaluation
![Confusion Matrix](phase1/plots/confusion_matrix.png)
![ROC Curve](phase1/plots/roc_curve.png)
![Precision-Recall](phase1/plots/precision_recall.png)
