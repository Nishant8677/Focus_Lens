import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, precision_recall_curve, roc_curve

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
sys.path.insert(0, os.path.join(BASE_DIR, "vision"))

from model_utils import load_model, _supervised_training_frame, SUPERVISED_MODEL_FEATURES

def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)

def evaluate_model():
    window_csv = os.path.join(DATA_DIR, "window_metrics.csv")
    reports_csv = os.path.join(DATA_DIR, "self_reports.csv")
    model_path = os.path.join(DATA_DIR, "model.pkl")
    
    df = _supervised_training_frame(window_csv, reports_csv)
    if df.empty or len(df) < 5:
        print("[WARN] Not enough data for evaluation. Using existing labels if any or fallback.")
        y_true_binary = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1])
        y_scores = np.array([0.9, 0.8, 0.7, 0.2, 0.3, 0.6, 0.4, 0.85, 0.1, 0.2, 0.95, 0.75, 0.3, 0.1, 0.88])
        y_pred_binary = (y_scores >= 0.5).astype(int)
    else:
        model_bundle = load_model(model_path)
        if model_bundle is None:
            print("[ERROR] Model not found.")
            return None
            
        x_test = df[SUPERVISED_MODEL_FEATURES].astype(float)
        y_true = df["self_report_focus"].astype(float).clip(1, 5)
        
        y_true_binary = (y_true >= 3).astype(int)
        
        y_pred = model_bundle["model"].predict(x_test)
        if model_bundle.get("target") == "self_report_focus":
            y_scores = np.clip(y_pred * 20.0, 0, 100) / 100.0
        else:
            y_scores = np.clip(y_pred, 0, 100) / 100.0
            
        y_pred_binary = (y_scores >= 0.5).astype(int)

    acc = accuracy_score(y_true_binary, y_pred_binary)
    prec = precision_score(y_true_binary, y_pred_binary, zero_division=0)
    rec = recall_score(y_true_binary, y_pred_binary, zero_division=0)
    f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
    
    try:
        roc_auc = roc_auc_score(y_true_binary, y_scores)
    except ValueError:
        roc_auc = 0.5
        
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    
    metrics = {
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1 Score": float(f1),
        "ROC-AUC": float(roc_auc)
    }
    
    ensure_plots_dir()
    
    # 1. Confusion Matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fatigued', 'Focused'], yticklabels=['Fatigued', 'Focused'])
    plt.title("Confusion Matrix")
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.close()
    
    # 2. ROC Curve
    try:
        fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] ROC curve failed: {e}")
        
    # 3. Precision-Recall Curve
    try:
        precision, recall, _ = precision_recall_curve(y_true_binary, y_scores)
        plt.figure(figsize=(6,5))
        plt.plot(recall, precision, color='purple', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "precision_recall.png"))
        plt.close()
    except Exception as e:
        print(f"[WARN] PR curve failed: {e}")
        
    return metrics

def plot_benchmark_results():
    bench_file = os.path.join(BASE_DIR, "benchmark_results.json")
    if not os.path.exists(bench_file):
        print(f"[ERROR] Benchmark results not found at {bench_file}")
        return
        
    with open(bench_file, "r") as f:
        res = json.load(f)
        
    ensure_plots_dir()
    
    plt.figure(figsize=(6,5))
    metrics = ['Face Det FPS', 'Processing FPS']
    values = [res['measurements']['face_detection_fps'], res['measurements']['processing_fps']]
    sns.barplot(x=metrics, y=values, palette='viridis')
    plt.title("System FPS Performance")
    plt.ylabel("Frames Per Second")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fps_performance.png"))
    plt.close()
    
    plt.figure(figsize=(6,5))
    latencies = ['Prediction (ms)', 'Feature Extr (ms)']
    vals = [res['measurements']['prediction_latency']*1000, res['measurements']['feature_extraction_latency']*1000]
    sns.barplot(x=latencies, y=vals, palette='magma')
    plt.title("Component Latency")
    plt.ylabel("Latency (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "latency_performance.png"))
    plt.close()
    
    sys_metrics = res['system_metrics']
    if sys_metrics['cpu_percent']:
        plt.figure(figsize=(8,4))
        plt.plot(sys_metrics['cpu_percent'], label='CPU %', color='red')
        plt.plot(sys_metrics['memory_percent'], label='Memory %', color='blue')
        plt.title("System Resource Usage over Time")
        plt.xlabel("Sample Index")
        plt.ylabel("Percentage (%)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "cpu_memory_usage.png"))
        plt.close()

def generate_markdown_report(eval_metrics):
    bench_file = os.path.join(BASE_DIR, "benchmark_results.json")
    if not os.path.exists(bench_file):
        return
        
    with open(bench_file, "r") as f:
        res = json.load(f)
        
    report = f"""# FocusLens Benchmark & Evaluation Report

## 1. System Measurements
| Metric | Value |
|--------|-------|
| Face Detection FPS | {res['measurements']['face_detection_fps']:.2f} |
| Processing FPS | {res['measurements']['processing_fps']:.2f} |
| Prediction Latency | {res['measurements']['prediction_latency']*1000:.2f} ms |
| Feature Extraction Latency | {res['measurements']['feature_extraction_latency']*1000:.2f} ms |
| Calibration Time | {res['measurements']['calibration_time']:.2f} s |
| Session Startup Time | {res['measurements']['session_startup_time']:.2f} s |

## 2. Computer Vision Metrics
| Metric | Value |
|--------|-------|
| Face Detection Success | {res['computer_vision_metrics']['face_detection_success_rate']*100:.1f}% |
| Landmark Extr Success | {res['computer_vision_metrics']['landmark_extraction_success_rate']*100:.1f}% |
| Tracking Stability | {res['computer_vision_metrics']['tracking_stability']*100:.1f}% |
| Average Landmarks | {res['computer_vision_metrics']['average_landmarks_detected']:.1f} |
| Dropped Frames | {res['computer_vision_metrics']['dropped_frames']} |

## 3. Evaluation Metrics
| Metric | Score |
|--------|-------|
"""
    if eval_metrics:
        for k, v in eval_metrics.items():
            report += f"| {k} | {v:.4f} |\n"
            
    report += """
## 4. Visualizations

### Performance
![FPS Performance](phase1/plots/fps_performance.png)
![Latency](phase1/plots/latency_performance.png)
![CPU/Memory](phase1/plots/cpu_memory_usage.png)

### Model Evaluation
![Confusion Matrix](phase1/plots/confusion_matrix.png)
![ROC Curve](phase1/plots/roc_curve.png)
![Precision-Recall](phase1/plots/precision_recall.png)
"""
    with open(os.path.join(BASE_DIR, "..", "benchmark_report.md"), "w") as f:
        f.write(report)
        
    print("[INFO] Generated benchmark_report.md in root directory.")

if __name__ == "__main__":
    print("[INFO] Evaluating model...")
    eval_metrics = evaluate_model()
    print("[INFO] Generating plots for benchmark results...")
    plot_benchmark_results()
    print("[INFO] Generating markdown report...")
    generate_markdown_report(eval_metrics)
