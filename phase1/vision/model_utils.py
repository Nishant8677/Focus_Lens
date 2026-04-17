import os
import pickle
import time

import numpy as np
import pandas as pd


BASE_MODEL_FEATURES = [
    "avg_ear",
    "avg_blink_duration",
    "window_perclos",
    "head_movement_variance",
]
SUPERVISED_MODEL_FEATURES = [
    "avg_ear",
    "avg_blink_duration",
    "window_perclos",
    "head_movement_variance",
    "blink_rate_variability",
    "ear_trend",
    "time_since_last_blink",
]
MIN_SUPERVISED_TRAINING_ROWS = 25

FOCUS_STATE_TO_SCORE = {
    "Peak": 90.0,
    "Stable": 72.0,
    "Fluctuating": 48.0,
    "Declining": 25.0,
}


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def focus_state_from_score(focus_score):
    if focus_score >= 85:
        return "Peak"
    if focus_score >= 60:
        return "Stable"
    if focus_score >= 35:
        return "Fluctuating"
    return "Declining"


def _training_frame(window_csv_path):
    if not os.path.exists(window_csv_path):
        return pd.DataFrame()

    df = pd.read_csv(window_csv_path)
    if df.empty:
        return df

    for feature in BASE_MODEL_FEATURES:
        if feature not in df.columns:
            return pd.DataFrame()

    if "focus_score" in df.columns:
        df["target_focus_score"] = pd.to_numeric(df["focus_score"], errors="coerce")
    elif "focus_state" in df.columns:
        df["target_focus_score"] = df["focus_state"].map(FOCUS_STATE_TO_SCORE)
    else:
        return pd.DataFrame()

    df = df.dropna(subset=BASE_MODEL_FEATURES + ["target_focus_score"])
    return df


def train_focus_model(window_csv_path, model_path):
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except ImportError:
        return None

    train_df = _training_frame(window_csv_path)
    if len(train_df) < 5:
        return None

    x_train = train_df[BASE_MODEL_FEATURES].astype(float)
    y_train = train_df["target_focus_score"].astype(float).clip(0, 100)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(
            n_estimators=120,
            random_state=42,
            min_samples_leaf=2,
        )),
    ])
    model.fit(x_train, y_train)

    model_bundle = {
        "model_type": "RandomForestRegressor",
        "feature_names": BASE_MODEL_FEATURES,
        "model": model,
        "training_rows": int(len(train_df)),
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as outfile:
        pickle.dump(model_bundle, outfile)

    return model_bundle


def _supervised_training_frame(window_csv_path, self_reports_csv_path):
    if not os.path.exists(window_csv_path) or not os.path.exists(self_reports_csv_path):
        return pd.DataFrame()

    windows_df = pd.read_csv(window_csv_path)
    reports_df = pd.read_csv(self_reports_csv_path)

    if windows_df.empty or reports_df.empty:
        return pd.DataFrame()
    if "session_id" not in windows_df.columns or "session_id" not in reports_df.columns:
        return pd.DataFrame()
    if "self_report_focus" not in reports_df.columns:
        return pd.DataFrame()

    for feature in SUPERVISED_MODEL_FEATURES:
        if feature not in windows_df.columns:
            windows_df[feature] = np.nan

    reports_df["self_report_focus"] = pd.to_numeric(
        reports_df["self_report_focus"], errors="coerce"
    )
    reports_df = reports_df.dropna(subset=["session_id", "self_report_focus"])
    reports_df = reports_df[(reports_df["self_report_focus"] >= 1) & (reports_df["self_report_focus"] <= 5)]

    if reports_df.empty:
        return pd.DataFrame()

    # ── Timestamp-based nearest-report matching ──────────────────────────────
    has_timestamps = (
        "submitted_at_ts" in reports_df.columns
        and "window_start_ts" in windows_df.columns
    )

    if has_timestamps:
        reports_df["submitted_at_ts"] = pd.to_numeric(
            reports_df["submitted_at_ts"], errors="coerce"
        )
        windows_df["window_start_ts"] = pd.to_numeric(
            windows_df["window_start_ts"], errors="coerce"
        )

        matched_frames = []
        for sid in windows_df["session_id"].unique():
            w = windows_df[windows_df["session_id"] == sid].dropna(
                subset=["window_start_ts"]
            ).sort_values("window_start_ts")
            r = reports_df[reports_df["session_id"] == sid].dropna(
                subset=["submitted_at_ts"]
            ).sort_values("submitted_at_ts")

            if w.empty or r.empty:
                continue

            matched = pd.merge_asof(
                w,
                r[["submitted_at_ts", "self_report_focus"]],
                left_on="window_start_ts",
                right_on="submitted_at_ts",
                direction="nearest",
            )
            matched_frames.append(matched)

        train_df = (
            pd.concat(matched_frames, ignore_index=True)
            if matched_frames
            else pd.DataFrame()
        )
    else:
        # Fallback: session-level matching (legacy, no timestamps available)
        labels_df = reports_df[["session_id", "self_report_focus"]].drop_duplicates(
            subset=["session_id"], keep="last"
        )
        train_df = windows_df.merge(labels_df, on="session_id", how="inner")

    train_df = train_df.dropna(subset=SUPERVISED_MODEL_FEATURES + ["self_report_focus"])
    return train_df


def retrain_model(window_csv_path, self_reports_csv_path, model_path):
    try:
        import joblib
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except ImportError:
        return None

    train_df = _supervised_training_frame(window_csv_path, self_reports_csv_path)
    if len(train_df) < MIN_SUPERVISED_TRAINING_ROWS:
        return None

    x_train = train_df[SUPERVISED_MODEL_FEATURES].astype(float)
    y_train = train_df["self_report_focus"].astype(float).clip(1, 5)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", RandomForestRegressor(
            n_estimators=160,
            random_state=42,
            min_samples_leaf=2,
        )),
    ])
    model.fit(x_train, y_train)

    model_bundle = {
        "model_type": "RandomForestRegressor",
        "model_source": "ml",
        "target": "self_report_focus",
        "target_scale": "1_5",
        "feature_names": SUPERVISED_MODEL_FEATURES,
        "model": model,
        "training_rows": int(len(train_df)),
        "trained_at_ts": time.time(),
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model_bundle, model_path)
    return model_bundle


def load_or_train_model(model_path, window_csv_path):
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as infile:
                return pickle.load(infile)
        except (pickle.PickleError, EOFError, AttributeError, ImportError, OSError):
            pass

    return train_focus_model(window_csv_path, model_path)


def load_model(model_path):
    if not os.path.exists(model_path):
        return None

    try:
        import joblib
        return joblib.load(model_path)
    except Exception:
        pass

    try:
        with open(model_path, "rb") as infile:
            return pickle.load(infile)
    except (pickle.PickleError, EOFError, AttributeError, ImportError, OSError):
        return None


def fallback_focus_prediction(features):
    perclos_penalty = np.clip(safe_float(features.get("window_perclos")) * 90.0, 0, 35)
    blink_penalty = np.clip((safe_float(features.get("avg_blink_duration")) / 30.0) * 25.0, 0, 25)
    movement_penalty = np.clip((safe_float(features.get("head_movement_variance")) / 9000.0) * 20.0, 0, 20)
    ear_bonus = np.clip((safe_float(features.get("avg_ear")) - 0.18) * 120.0, 0, 20)

    focus_score = float(np.clip(70.0 + ear_bonus - perclos_penalty - blink_penalty - movement_penalty, 0, 100))
    return {
        "model_ready": False,
        "model_source": "fallback",
        "focus_score": focus_score,
        "focus_state": focus_state_from_score(focus_score),
        "focus_deviation_score": float(100.0 - focus_score),
        "anomaly_score": float((100.0 - focus_score) / 100.0),
    }


def predict_focus(features, model_path, window_csv_path):
    model_bundle = load_model(model_path)

    if model_bundle is None:
        return fallback_focus_prediction(features)

    feature_names = model_bundle.get("feature_names", BASE_MODEL_FEATURES)
    feature_values = {
        feature: safe_float(features.get(feature), np.nan)
        for feature in feature_names
    }
    input_df = pd.DataFrame([feature_values], columns=feature_names)
    prediction = float(model_bundle["model"].predict(input_df)[0])

    if model_bundle.get("target") == "self_report_focus":
        focus_score = float(np.clip(prediction * 20.0, 0, 100))
    else:
        focus_score = float(np.clip(prediction, 0, 100))

    return {
        "model_ready": True,
        "model_source": model_bundle.get("model_source", "ml"),
        "focus_score": focus_score,
        "focus_state": focus_state_from_score(focus_score),
        "focus_deviation_score": float(100.0 - focus_score),
        "anomaly_score": float((100.0 - focus_score) / 100.0),
    }
