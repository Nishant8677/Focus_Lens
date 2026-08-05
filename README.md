<p align="center">
  <h1 align="center">🔬 FocusLens</h1>
  <p align="center">
    <strong>Smart Study Companion: A Computer Vision System for Focus Pattern Discovery and Break Optimization</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
    <img src="https://img.shields.io/badge/MediaPipe-Face%20Mesh-00A98F" alt="MediaPipe">
    <img src="https://img.shields.io/badge/scikit--learn-RF-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
    <img src="https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  </p>
</p>

---

<p align="center">
  <img src="assets/demo.gif" alt="FocusLens Presentation Demo" width="640">
</p>

---

A **non-intrusive, real-time focus analysis system** that uses a standard webcam to monitor facial biomarkers, quantify attention levels, and discover focus patterns across study sessions — powered by MediaPipe Face Mesh, Random Forest regression, and LSTM temporal modelling.

## ✨ Features

- **Real-time focus scoring** — Continuous Focus Score (0–100) from webcam video using facial landmark tracking
- **Personalised baselines** — 2-minute calibration phase adapts to your unique facial physiology
- **Dual ML models** — Random Forest (primary) + LSTM (experimental) for focus prediction
- **Adaptive break recommendations** — Personalised break thresholds that evolve with your usage
- **Interactive dashboard** — Streamlit-based analytics with focus trends, session comparisons, and model insights
- **Self-analysis reports** — Cross-session pattern discovery to optimize study habits

## 🏗️ Architecture

```
Webcam → MediaPipe Face Mesh → Feature Extraction → 60s Window Aggregation → ML Prediction → Dashboard
          (478 landmarks)       (EAR, PERCLOS,        (Z-scores,              (Random Forest    (Focus trends,
                                 Blinks, Head Pose)    deviation scores)        + LSTM)           break alerts)
```

## 📁 Project Structure

```
Fatigue_Detection/
├── phase1/
│   ├── vision/                    # Core vision pipeline
│   │   ├── vision_logger.py       # Main: webcam loop + aggregation
│   │   ├── ear_utils.py           # Eye Aspect Ratio computation
│   │   ├── blink_utils.py         # Blink detection state machine
│   │   ├── head_pose_utils.py     # Head pose via PnP solving
│   │   ├── model_utils.py         # Random Forest training & prediction
│   │   ├── anomaly_utils.py       # Z-score stability analysis
│   │   ├── session_utils.py       # User profiles & session reports
│   │   └── lstm_experiment.py     # LSTM temporal model (experimental)
│   ├── dashboard/
│   │   └── app.py                 # Streamlit analytics dashboard
│   └── data/                      # Generated data & models
├── presentation.html              # Project presentation (19 slides)
├── research_report.html           # Academic-style project report
├── requirements.txt               # Python dependencies
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Webcam

### Installation

```bash
# Clone the repository
git clone https://github.com/Nishant8677/Focus_Lens.git
cd Fatigue_Detection

# Create virtual environment
python -m venv fatigue_env
fatigue_env\Scripts\activate   # Windows
# source fatigue_env/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### Run a focus monitoring session
```bash
cd phase1/vision
python vision_logger.py run
```

**Controls during session:**
- `M` — Toggle face mesh overlay
- `ESC` — End session
- Focus self-reports prompted every 2 minutes

#### Launch the analytics dashboard
```bash
streamlit run phase1/dashboard/app.py
```

#### Other CLI commands
```bash
python phase1/vision/vision_logger.py profile         # View user profile
python phase1/vision/vision_logger.py latest-report    # View last session report
python phase1/vision/vision_logger.py evaluate         # Refresh evaluation summary
```

## 📊 Key Metrics

| Metric | Description |
|--------|-------------|
| **EAR** (Eye Aspect Ratio) | Measures eye openness — drops during blinks/closure |
| **PERCLOS** | % of time eyes closed in 60s window — attention biomarker |
| **Blink Rate** | Blinks per minute — elevated rates signal declining focus |
| **Head Pose** | Pitch/yaw angles — tracks distraction and head drooping |
| **Focus Score** | ML-predicted composite score (0–100) |
| **Fatigue Score** | Weighted: 45% PERCLOS + 25% blink rate + 30% focus trend |

## 🧠 Models

### Random Forest (Primary)
- **Features:** 7 physiological metrics
- **Target:** Self-reported focus (1–5) → scaled to 0–100
- **Pipeline:** `SimpleImputer(median)` → `RandomForestRegressor(n=160)`
- **Retraining:** Automatic after every session

### LSTM (Experimental)
- **Architecture:** `LSTM(7→32) → Linear(32→1)`
- **Sequence:** 5 consecutive windows
- **Purpose:** Captures temporal focus evolution patterns

## 📊 Benchmarks & Evaluation

We rigorously evaluate system latency, computer vision extraction rates, and focus prediction metrics to ensure real-time performance.

For comprehensive benchmark reports and system measurements, please view the [Benchmark Report](benchmark_report.md).
- Evaluates CPU/Memory overhead using `psutil`.
- Tracks Precision, Recall, F1 Score, and ROC-AUC.
- Generates Confusion Matrix and Latency profiles.

To run the benchmarking suite yourself:
```bash
python phase1/benchmark.py --frames 200
python phase1/evaluation.py
```

## 📖 Documentation
- **[Presentation](presentation.html)** — 19-slide interactive presentation
- **[Research Report](research_report.html)** — Full academic-style project report

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| Computer Vision | OpenCV, MediaPipe Face Mesh |
| ML (Primary) | scikit-learn (Random Forest) |
| ML (Experimental) | PyTorch (LSTM) |
| Data Processing | Pandas, NumPy |
| Dashboard | Streamlit, Matplotlib |

## 📝 License

This project is for academic/educational purposes.
