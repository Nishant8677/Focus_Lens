import cv2
import mediapipe as mp
import time
import pandas as pd
import os
import json
import csv
import argparse
import numpy as np
from collections import deque

from ear_utils import compute_ear, LEFT_EYE, RIGHT_EYE
from blink_utils import BlinkDetector
from head_pose_utils import get_head_pose
from model_utils import predict_focus, retrain_model
from session_utils import (
    append_self_report,
    append_session_report,
    build_evaluation_summary,
    build_session_summary,
    ensure_session_storage,
    get_personalized_break_threshold,
    load_or_init_profile,
    load_json,
    make_session_id,
    prompt_self_report,
    save_profile,
    update_profile,
    write_evaluation_summary,
    write_session_summary,
)

# ================= CONFIG =================
EAR_THRESHOLD = 0.22
FPS_APPROX = 10
PERCLOS_WINDOW_SEC = 60
WRITE_EVERY_N_FRAMES = 5

CALIBRATION_MINUTES = 2
AGGREGATION_WINDOW_SEC = 60
FOCUS_SCORE_SMOOTHING = 0.4
BREAK_SCORE_THRESHOLD = 55.0
BREAK_CONSECUTIVE_WINDOWS = 2
FATIGUE_PERCLOS_WEIGHT = 0.45
FATIGUE_BLINK_RATE_WEIGHT = 0.25
FATIGUE_TREND_WEIGHT = 0.30
# =========================================

PERCLOS_FRAMES = FPS_APPROX * PERCLOS_WINDOW_SEC
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))
CSV_PATH = os.path.join(DATA_DIR, "vision.csv")
BASELINE_PATH = os.path.join(DATA_DIR, "baseline_metrics.json")
WINDOW_CSV_PATH = os.path.join(DATA_DIR, "window_metrics.csv")
REFERENCE_WINDOW_CSV_PATH = os.path.join(DATA_DIR, "reference_window_metrics.csv")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
PROFILE_PATH = os.path.join(DATA_DIR, "user_profile.json")
SELF_REPORTS_CSV_PATH = os.path.join(DATA_DIR, "self_reports.csv")
SESSION_REPORTS_CSV_PATH = os.path.join(DATA_DIR, "session_reports.csv")
EVALUATION_SUMMARY_PATH = os.path.join(DATA_DIR, "evaluation_summary.json")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")
WINDOW_COLUMNS = [
    "session_id",
    "window_start_ts",
    "window_end_ts",
    "window_duration_sec",
    "avg_ear",
    "blink_rate_per_min",
    "avg_blink_duration",
    "blink_rate_variability",
    "window_perclos",
    "head_movement_variance",
    "ear_trend",
    "focus_trend",
    "time_since_last_blink",
    "z_ear",
    "z_blink_duration",
    "z_perclos",
    "z_head_movement",
    "deviation_score",
    "anomaly_score",
    "focus_deviation_score",
    "focus_score",
    "focus_score_smooth",
    "focus_state",
    "model_source",
    "fatigue_score",
    "decline_flag",
    "break_recommended",
    "break_reason",
]
SESSION_ID = ""


def safe_mean(values, default=0.0):
    return float(np.mean(values)) if values else default


def safe_std(values, default=1e-6):
    if len(values) < 2:
        return default
    value = float(np.std(values))
    return value if value > default else default


def z_score(value, mean, std, eps=1e-6):
    return (value - mean) / max(std, eps)


def ensure_file_layout():
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    ensure_session_storage({
        "reports_dir": REPORTS_DIR,
        "session_reports_csv": SESSION_REPORTS_CSV_PATH,
        "self_reports_csv": SELF_REPORTS_CSV_PATH,
    })

    if not os.path.exists(CSV_PATH):
        pd.DataFrame(columns=[
            "timestamp",
            "ear",
            "blink",
            "blink_duration",
            "perclos",
            "pitch",
            "yaw"
        ]).to_csv(CSV_PATH, index=False)

    if not os.path.exists(WINDOW_CSV_PATH):
        pd.DataFrame(columns=WINDOW_COLUMNS).to_csv(WINDOW_CSV_PATH, index=False)
        return

    repair_window_csv(WINDOW_CSV_PATH)
    existing = pd.read_csv(WINDOW_CSV_PATH)
    missing_columns = [col for col in WINDOW_COLUMNS if col not in existing.columns]

    if missing_columns:
        for col in missing_columns:
            existing[col] = np.nan
        existing = existing[WINDOW_COLUMNS]
        existing.to_csv(WINDOW_CSV_PATH, index=False)


def repair_window_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as infile:
        rows = list(csv.reader(infile))

    if not rows:
        pd.DataFrame(columns=WINDOW_COLUMNS).to_csv(path, index=False)
        return

    header = rows[0]
    data_rows = rows[1:]
    expected_len = len(WINDOW_COLUMNS)
    legacy_aliases = {
        "fatigue_score": "focus_deviation_score",
        "fatigue_flag": "decline_flag",
        "fatigue_level": "focus_state",
    }
    normalized_header = [legacy_aliases.get(col, col) for col in header]
    changed = normalized_header != WINDOW_COLUMNS
    normalized_rows = []

    for row in data_rows:
        if not row:
            continue
        row_map = {}
        for idx, value in enumerate(row):
            if idx >= len(normalized_header):
                changed = True
                break
            row_map[normalized_header[idx]] = value

        normalized_row = []
        for column in WINDOW_COLUMNS:
            normalized_row.append(row_map.get(column, ""))
            if column not in row_map:
                changed = True
        normalized_rows.append(normalized_row)

    if changed:
        with open(path, "w", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(WINDOW_COLUMNS)
            writer.writerows(normalized_rows)


def load_historical_window_rows(path):
    if not os.path.exists(path):
        return []

    history_df = pd.read_csv(path)
    feature_columns = [
        "avg_ear",
        "avg_blink_duration",
        "window_perclos",
        "head_movement_variance",
    ]

    if history_df.empty:
        return []

    valid_history = history_df.dropna(subset=feature_columns)
    return valid_history.to_dict(orient="records")


def resolve_reference_history_path():
    if os.path.exists(REFERENCE_WINDOW_CSV_PATH):
        repair_window_csv(REFERENCE_WINDOW_CSV_PATH)
        reference_rows = load_historical_window_rows(REFERENCE_WINDOW_CSV_PATH)
        if reference_rows:
            return REFERENCE_WINDOW_CSV_PATH
    return WINDOW_CSV_PATH


def load_last_focus_state(path):
    if not os.path.exists(path):
        return None, None, "", False, ""

    history_df = pd.read_csv(path)
    if history_df.empty or "focus_score" not in history_df.columns:
        return None, None, "", False, ""

    scored_rows = history_df.dropna(subset=["focus_score"])
    if scored_rows.empty:
        return None, None, "", False, ""

    last_row = scored_rows.iloc[-1]
    focus_score_smooth = None
    if "focus_score_smooth" in last_row and pd.notna(last_row["focus_score_smooth"]):
        focus_score_smooth = float(last_row["focus_score_smooth"])

    focus_state = ""
    if "focus_state" in last_row and pd.notna(last_row["focus_state"]):
        focus_state = str(last_row["focus_state"])

    break_recommended = False
    if "break_recommended" in last_row and pd.notna(last_row["break_recommended"]):
        break_recommended = str(last_row["break_recommended"]).lower() == "true"

    break_reason = ""
    if "break_reason" in last_row and pd.notna(last_row["break_reason"]):
        break_reason = str(last_row["break_reason"])

    return float(last_row["focus_score"]), focus_score_smooth, focus_state, break_recommended, break_reason


def build_baseline(calibration_state):
    baseline = {
        "session_id": SESSION_ID,
        "calibration_minutes": CALIBRATION_MINUTES,
        "mean_ear": safe_mean(calibration_state["ears"]),
        "std_ear": safe_std(calibration_state["ears"]),
        "mean_blink_duration": safe_mean(calibration_state["blink_durations"]),
        "std_blink_duration": safe_std(calibration_state["blink_durations"]),
        "mean_perclos": safe_mean(calibration_state["perclos"]),
        "std_perclos": safe_std(calibration_state["perclos"]),
        "mean_pitch_variation": safe_mean(calibration_state["head_movement"]),
        "std_pitch_variation": safe_std(calibration_state["head_movement"]),
        "sample_count": len(calibration_state["ears"]),
        "created_at_ts": time.time()
    }
    return baseline


def summarize_window(window_state, baseline):
    duration_sec = window_state["end_ts"] - window_state["start_ts"]
    duration_min = max(duration_sec / 60.0, 1e-6)

    avg_ear = safe_mean(window_state["ears"])
    blink_rate_per_min = window_state["blink_count"] / duration_min
    avg_blink_duration = safe_mean(window_state["blink_durations"])
    blink_rate_variability = safe_std(window_state["blink_durations"], default=0.0)
    window_perclos = safe_mean(window_state["eye_closed_flags"])
    head_movement_variance = float(np.var(window_state["head_movement"])) if window_state["head_movement"] else 0.0
    ear_trend = 0.0
    if len(window_state["ears"]) >= 2:
        ear_trend = float(window_state["ears"][-1] - window_state["ears"][0])
    time_since_last_blink = np.nan
    if window_state["last_blink_ts"] is not None:
        time_since_last_blink = window_state["end_ts"] - window_state["last_blink_ts"]

    row = {
        "session_id": SESSION_ID,
        "window_start_ts": window_state["start_ts"],
        "window_end_ts": window_state["end_ts"],
        "window_duration_sec": duration_sec,
        "avg_ear": avg_ear,
        "blink_rate_per_min": blink_rate_per_min,
        "avg_blink_duration": avg_blink_duration,
        "blink_rate_variability": blink_rate_variability,
        "window_perclos": window_perclos,
        "head_movement_variance": head_movement_variance,
        "ear_trend": ear_trend,
        "focus_trend": np.nan,
        "time_since_last_blink": time_since_last_blink,
        "z_ear": np.nan,
        "z_blink_duration": np.nan,
        "z_perclos": np.nan,
        "z_head_movement": np.nan,
        "deviation_score": np.nan,
        "anomaly_score": np.nan,
        "focus_deviation_score": np.nan,
        "focus_score": np.nan,
        "focus_score_smooth": np.nan,
        "focus_state": "",
        "model_source": "",
        "fatigue_score": np.nan,
        "decline_flag": False,
        "break_recommended": False,
        "break_reason": "",
    }

    if baseline is not None:
        z_ear = z_score(avg_ear, baseline["mean_ear"], baseline["std_ear"])
        z_blink_duration = z_score(
            avg_blink_duration,
            baseline["mean_blink_duration"],
            baseline["std_blink_duration"]
        )
        z_perclos = z_score(window_perclos, baseline["mean_perclos"], baseline["std_perclos"])
        z_head_movement = z_score(
            head_movement_variance,
            baseline["mean_pitch_variation"],
            baseline["std_pitch_variation"]
        )

        deviation_score = float(np.mean([
            abs(z_ear),
            abs(z_blink_duration),
            abs(z_perclos),
            abs(z_head_movement)
        ]))

        row.update({
            "z_ear": z_ear,
            "z_blink_duration": z_blink_duration,
            "z_perclos": z_perclos,
            "z_head_movement": z_head_movement,
            "deviation_score": deviation_score
        })

    return row


def open_camera(camera_index):
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    return cap


def run_logger(camera_index=0):
    global SESSION_ID
    global BREAK_SCORE_THRESHOLD

    ensure_file_layout()
    SESSION_ID = make_session_id()
    profile = load_or_init_profile(PROFILE_PATH, REFERENCE_WINDOW_CSV_PATH, BREAK_SCORE_THRESHOLD)
    break_threshold = get_personalized_break_threshold(profile, BREAK_SCORE_THRESHOLD)

    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True
    )

    blink_detector = BlinkDetector(EAR_THRESHOLD)
    eye_closed_buffer = deque(maxlen=PERCLOS_FRAMES)
    focus_score_history = deque(maxlen=3)

    calibration_state = {
        "ears": [],
        "blink_durations": [],
        "perclos": [],
        "head_movement": []
    }

    window_state = {
        "start_ts": None,
        "end_ts": None,
        "ears": [],
        "blink_count": 0,
        "blink_durations": [],
        "last_blink_ts": None,
        "eye_closed_flags": [],
        "head_movement": []
    }

    baseline = None
    session_start_ts = time.time()
    calibration_start_ts = None
    calibration_done = False
    last_window_deviation = None
    last_focus_score, last_focus_score_smooth, last_focus_state, last_break_recommended, last_break_reason = (
        load_last_focus_state(WINDOW_CSV_PATH)
    )
    consecutive_low_focus_windows = 0
    session_window_rows = []

    # ── CHANGE 1: mid-session micro self-report state ──────────────────────────
    self_reports = []
    last_prompt_time = time.time()
    PROMPT_INTERVAL = 120   # 2 minutes
    MAX_SELF_REPORTS = 5
    # ──────────────────────────────────────────────────────────────────────────

    prev_pitch = None
    prev_yaw = None

    try:
        cap = open_camera(camera_index)
    except KeyboardInterrupt:
        print("[INFO] Camera startup interrupted.")
        return

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {camera_index}.")
        print("[INFO] Try another camera index, for example: vision_logger.py run --camera-index 1")
        return

    frame_count = 0
    show_mesh = True

    print("[INFO] Vision Logger running | M = toggle mesh | ESC = exit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                face = results.multi_face_landmarks[0]
                h, w, _ = frame.shape

                if show_mesh:
                    mp_drawing.draw_landmarks(
                        frame,
                        face,
                        mp_face_mesh.FACEMESH_TESSELATION,
                        None,
                        mp_styles.get_default_face_mesh_tesselation_style()
                    )

            if not results.multi_face_landmarks:
                cv2.imshow("Vision Logger", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == ord('m') or key == ord('M'):
                    show_mesh = not show_mesh
                continue

            ear = (
                compute_ear(face.landmark, LEFT_EYE, w, h) +
                compute_ear(face.landmark, RIGHT_EYE, w, h)
            ) / 2

            blink, blink_duration = blink_detector.update(ear)

            eye_closed = 1 if ear < EAR_THRESHOLD else 0
            eye_closed_buffer.append(eye_closed)
            perclos = sum(eye_closed_buffer) / len(eye_closed_buffer)

            pitch, yaw = get_head_pose(face.landmark, (h, w))

            if prev_pitch is None or prev_yaw is None:
                head_movement = 0.0
            else:
                head_movement = abs(pitch - prev_pitch) + abs(yaw - prev_yaw)

            prev_pitch = pitch
            prev_yaw = yaw

            timestamp = time.time()
            frame_count += 1

            # ── CHANGE 2: mid-session micro self-report prompt ─────────────────
            if (timestamp - last_prompt_time) >= PROMPT_INTERVAL and len(self_reports) < MAX_SELF_REPORTS:
                try:
                    print("\n[INPUT] Rate your focus (1–5): ", end="", flush=True)
                    rating = input()
                    if rating.isdigit():
                        rating_val = int(rating)
                        if 1 <= rating_val <= 5:
                            self_reports.append((timestamp, rating_val))
                            print(f"[INFO] Recorded self-report: {rating_val}")
                        else:
                            print("[WARN] Rating must be 1–5")
                    else:
                        print("[WARN] Invalid input")
                except Exception as e:
                    print(f"[WARN] Input failed: {e}")
                last_prompt_time = timestamp
            # ──────────────────────────────────────────────────────────────────

            if frame_count % WRITE_EVERY_N_FRAMES == 0:
                pd.DataFrame([[
                    timestamp, ear, int(blink),
                    blink_duration, perclos, pitch, yaw
                ]]).to_csv(CSV_PATH, mode="a", header=False, index=False)

            if calibration_start_ts is None:
                calibration_start_ts = timestamp

            if not calibration_done:
                calibration_state["ears"].append(ear)
                calibration_state["perclos"].append(perclos)
                calibration_state["head_movement"].append(head_movement)
                if blink:
                    calibration_state["blink_durations"].append(blink_duration)

                if (timestamp - calibration_start_ts) >= (CALIBRATION_MINUTES * 60):
                    baseline = build_baseline(calibration_state)
                    with open(BASELINE_PATH, "w", encoding="utf-8") as f:
                        json.dump(baseline, f, indent=2)
                    calibration_done = True
                    print("[INFO] Baseline calibration complete and saved.")

            if window_state["start_ts"] is None:
                window_state["start_ts"] = timestamp

            window_state["end_ts"] = timestamp
            window_state["ears"].append(ear)
            window_state["eye_closed_flags"].append(eye_closed)
            window_state["head_movement"].append(head_movement)

            if blink:
                window_state["blink_count"] += 1
                window_state["blink_durations"].append(blink_duration)
                window_state["last_blink_ts"] = timestamp

            if (window_state["end_ts"] - window_state["start_ts"]) >= AGGREGATION_WINDOW_SEC:
                row = summarize_window(window_state, baseline)
                analysis_result = predict_focus(row, MODEL_PATH, WINDOW_CSV_PATH)
                focus_score = analysis_result["focus_score"]
                prior_focus_scores = [
                    score for score in focus_score_history
                    if not pd.isna(score)
                ]
                if len(prior_focus_scores) >= 2 and not pd.isna(focus_score):
                    focus_trend = focus_score - prior_focus_scores[0]
                else:
                    focus_trend = 0.0

                if not pd.isna(focus_score):
                    if last_focus_score_smooth is None:
                        focus_score_smooth = focus_score
                    else:
                        focus_score_smooth = (
                            FOCUS_SCORE_SMOOTHING * focus_score +
                            (1.0 - FOCUS_SCORE_SMOOTHING) * last_focus_score_smooth
                        )
                else:
                    focus_score_smooth = np.nan

                perclos_component = float(np.clip(row["window_perclos"] * 100.0, 0, 100))
                blink_component = float(np.clip((row["blink_rate_per_min"] / 45.0) * 100.0, 0, 100))
                trend_component = float(np.clip((abs(min(focus_trend, 0.0)) / 35.0) * 100.0, 0, 100))
                fatigue_score = float(
                    FATIGUE_PERCLOS_WEIGHT * perclos_component +
                    FATIGUE_BLINK_RATE_WEIGHT * blink_component +
                    FATIGUE_TREND_WEIGHT * trend_component
                )
                decreasing_focus_trend = focus_trend < 0.0

                break_recommended = fatigue_score > break_threshold and decreasing_focus_trend
                break_reason = "Negative focus trend with elevated fatigue score" if break_recommended else ""

                row.update({
                    "anomaly_score": analysis_result["anomaly_score"],
                    "focus_deviation_score": analysis_result["focus_deviation_score"],
                    "focus_score": analysis_result["focus_score"],
                    "focus_score_smooth": focus_score_smooth,
                    "focus_state": analysis_result["focus_state"],
                    "model_source": analysis_result["model_source"],
                    "focus_trend": focus_trend,
                    "fatigue_score": fatigue_score,
                    "decline_flag": decreasing_focus_trend,
                    "break_recommended": break_recommended,
                    "break_reason": break_reason,
                })
                if not pd.isna(focus_score):
                    focus_score_history.append(focus_score)

                pd.DataFrame([[row[col] for col in WINDOW_COLUMNS]], columns=WINDOW_COLUMNS).to_csv(
                    WINDOW_CSV_PATH, mode="a", header=False, index=False
                )
                session_window_rows.append(dict(row))

                if baseline is not None and not pd.isna(row["deviation_score"]):
                    last_window_deviation = row["deviation_score"]
                if analysis_result["model_ready"]:
                    last_focus_score = analysis_result["focus_score"]
                    last_focus_score_smooth = focus_score_smooth
                    last_focus_state = analysis_result["focus_state"]
                    last_break_recommended = break_recommended
                    last_break_reason = break_reason

                window_state = {
                    "start_ts": timestamp,
                    "end_ts": timestamp,
                    "ears": [],
                    "blink_count": 0,
                    "blink_durations": [],
                    "last_blink_ts": None,
                    "eye_closed_flags": [],
                    "head_movement": []
                }

            cv2.putText(frame, f"EAR: {ear:.2f}", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"PERCLOS: {perclos:.2f}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"Pitch: {pitch:.1f}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Yaw: {yaw:.1f}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if blink:
                cv2.putText(frame, "BLINK", (20, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            if not calibration_done:
                elapsed = timestamp - calibration_start_ts
                progress = min(100.0, (elapsed / (CALIBRATION_MINUTES * 60)) * 100.0)
                cv2.putText(frame, f"Calibrating: {progress:.1f}%", (20, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            else:
                cv2.putText(frame, "Baseline: READY", (20, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Break Threshold: {break_threshold:.1f}", (20, 390),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if last_window_deviation is not None:
                cv2.putText(frame, f"Window Deviation: {last_window_deviation:.2f}", (20, 210),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if last_focus_score is not None:
                cv2.putText(frame, f"Focus Score: {last_focus_score:.1f}", (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if last_focus_score_smooth is not None:
                    cv2.putText(frame, f"Focus Score Smoothed: {last_focus_score_smooth:.1f}", (20, 270),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Focus State: {last_focus_state}", (20, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if last_break_recommended:
                    cv2.putText(frame, "BREAK RECOMMENDED", (20, 330),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if last_break_reason:
                        cv2.putText(frame, last_break_reason, (20, 360),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("Vision Logger", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord('m') or key == ord('M'):
                show_mesh = not show_mesh
    except KeyboardInterrupt:
        print("[INFO] Vision logger interrupted.")

    cap.release()
    cv2.destroyAllWindows()

    # ── CHANGE 3: use mid-session reports if available, else fall back ─────────
    if len(self_reports) == 0:
        # fallback: original end-of-session single prompt
        self_report_focus = prompt_self_report()
        append_self_report(SELF_REPORTS_CSV_PATH, SESSION_ID, self_report_focus)
    else:
        for ts, rating in self_reports:
            append_self_report(SELF_REPORTS_CSV_PATH, SESSION_ID, rating, ts)
        # use last rating as the session-level summary value for build_session_summary
        self_report_focus = self_reports[-1][1]
    # ──────────────────────────────────────────────────────────────────────────

    session_end_ts = time.time()
    session_summary = build_session_summary(
        session_id=SESSION_ID,
        session_start_ts=session_start_ts,
        session_end_ts=session_end_ts,
        session_rows=session_window_rows,
        self_report_focus=self_report_focus,
    )
    write_session_summary(session_summary, REPORTS_DIR)
    append_session_report(SESSION_REPORTS_CSV_PATH, session_summary)
    retrained_model = retrain_model(WINDOW_CSV_PATH, SELF_REPORTS_CSV_PATH, MODEL_PATH)
    profile = update_profile(profile, session_summary)
    save_profile(PROFILE_PATH, profile)
    evaluation_summary = build_evaluation_summary(SESSION_REPORTS_CSV_PATH, SELF_REPORTS_CSV_PATH)
    write_evaluation_summary(EVALUATION_SUMMARY_PATH, evaluation_summary)

    print("[INFO] Vision logging stopped safely.")
    print(f"[INFO] Session summary: {session_summary['session_summary_path']}")
    print(f"[INFO] Evaluation summary: {EVALUATION_SUMMARY_PATH}")
    if retrained_model is not None:
        print(f"[INFO] Model retrained with {retrained_model['training_rows']} labeled windows.")
    else:
        print("[INFO] Model retraining skipped until at least 50 labeled windows are available.")


def print_profile():
    ensure_file_layout()
    profile = load_or_init_profile(PROFILE_PATH, REFERENCE_WINDOW_CSV_PATH, BREAK_SCORE_THRESHOLD)
    print(json.dumps(profile, indent=2))


def print_latest_report():
    ensure_file_layout()
    profile = load_or_init_profile(PROFILE_PATH, REFERENCE_WINDOW_CSV_PATH, BREAK_SCORE_THRESHOLD)
    summary_path = profile.get("last_session_summary_path", "")
    if not summary_path or not os.path.exists(summary_path):
        print("[INFO] No session report available yet.")
        return
    print(json.dumps(load_json(summary_path, {}), indent=2))


def refresh_evaluation():
    ensure_file_layout()
    evaluation_summary = build_evaluation_summary(SESSION_REPORTS_CSV_PATH, SELF_REPORTS_CSV_PATH)
    write_evaluation_summary(EVALUATION_SUMMARY_PATH, evaluation_summary)
    print(json.dumps(evaluation_summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Focus Optimization Assistant CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "profile", "evaluate", "latest-report"],
        help="run webcam session or inspect generated deployability artifacts",
    )
    args = parser.parse_args()

    if args.command == "run":
        run_logger()
    elif args.command == "profile":
        print_profile()
    elif args.command == "evaluate":
        refresh_evaluation()
    elif args.command == "latest-report":
        print_latest_report()


if __name__ == "__main__":
    main()