import json
import math
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd


def _json_safe(payload):
    """Replace non-finite floats with None so the result is valid JSON.

    These summaries use NaN to mean "not measured" -- a session with no focus
    decline has no decline_onset_min. json.dump writes that as a bare NaN
    literal, which Python reads back but which is not JSON: JSON.parse, jq and
    most non-Python parsers reject the file outright. null is the correct
    encoding for an absent measurement.
    """
    if isinstance(payload, dict):
        return {key: _json_safe(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_json_safe(value) for value in payload]
    if isinstance(payload, float) and not math.isfinite(payload):
        return None
    return payload


SESSION_REPORT_COLUMNS = [
    "session_id",
    "session_start_ts",
    "session_end_ts",
    "session_duration_min",
    "window_count",
    "avg_focus_score",
    "avg_focus_score_smooth",
    "peak_focus_score",
    "peak_focus_window_start_ts",
    "decline_onset_min",
    "break_count",
    "stable_window_ratio",
    "self_report_focus",
    "session_summary_path",
]

# 🔥 UPDATED: supports multiple reports
SELF_REPORT_COLUMNS = [
    "session_id",
    "submitted_at_ts",
    "self_report_focus",
]


def make_session_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_csv(path, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        pd.DataFrame(columns=columns).to_csv(path, index=False)


def ensure_session_storage(paths):
    os.makedirs(paths["reports_dir"], exist_ok=True)
    ensure_csv(paths["session_reports_csv"], SESSION_REPORT_COLUMNS)
    ensure_csv(paths["self_reports_csv"], SELF_REPORT_COLUMNS)


# ================= PROFILE =================

def load_or_init_profile(path, reference_path, default_break_threshold):
    profile = {
        "created_at_ts": time.time(),
        "sessions_completed": 0,
        "reference_window_path": reference_path,
        "rolling_avg_focus_score": None,
        "rolling_avg_decline_onset_min": None,
        "personalized_break_threshold": default_break_threshold,
        "last_session_id": "",
        "last_session_summary_path": "",
    }

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as infile:
            loaded = json.load(infile)
        profile.update(loaded)

    return profile


def save_profile(path, profile):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as outfile:
        json.dump(_json_safe(profile), outfile, indent=2, allow_nan=False)


def get_personalized_break_threshold(profile, fallback):
    value = profile.get("personalized_break_threshold", fallback)
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


# ================= SELF REPORT =================

def prompt_self_report():
    prompt = "Enter self-rated focus for this session (1-5) or press Enter to skip: "
    try:
        raw_value = input(prompt).strip()
    except EOFError:
        return None

    if not raw_value:
        return None

    try:
        rating = int(raw_value)
    except ValueError:
        return None

    if 1 <= rating <= 5:
        return rating
    return None


# 🔥 UPDATED FUNCTION (CRITICAL)
def append_self_report(path, session_id, self_report_focus, timestamp=None):
    if self_report_focus is None:
        return

    if timestamp is None:
        timestamp = time.time()

    row = {
        "session_id": session_id,
        "submitted_at_ts": timestamp,
        "self_report_focus": self_report_focus,
    }

    pd.DataFrame([row], columns=SELF_REPORT_COLUMNS).to_csv(
        path, mode="a", header=False, index=False
    )


# ================= SESSION SUMMARY =================

def build_session_summary(session_id, session_start_ts, session_end_ts, session_rows, self_report_focus):
    scored_rows = [
        row for row in session_rows
        if not pd.isna(row.get("focus_score", np.nan))
    ]

    session_duration_min = max((session_end_ts - session_start_ts) / 60.0, 0.0)

    summary = {
        "session_id": session_id,
        "session_start_ts": session_start_ts,
        "session_end_ts": session_end_ts,
        "session_duration_min": session_duration_min,
        "window_count": len(session_rows),
        "avg_focus_score": np.nan,
        "avg_focus_score_smooth": np.nan,
        "peak_focus_score": np.nan,
        "peak_focus_window_start_ts": np.nan,
        "decline_onset_min": np.nan,
        "break_count": 0,
        "stable_window_ratio": np.nan,
        "self_report_focus": self_report_focus,  # last or fallback
        "session_summary_path": "",
    }

    if not scored_rows:
        return summary

    focus_scores = [row["focus_score"] for row in scored_rows]
    smooth_scores = [
        row["focus_score_smooth"] for row in scored_rows
        if not pd.isna(row.get("focus_score_smooth", np.nan))
    ]

    stable_windows = [
        row for row in scored_rows
        if row.get("focus_state") in {"Peak", "Stable"}
    ]

    peak_row = max(scored_rows, key=lambda row: row["focus_score"])

    decline_rows = [
        row for row in scored_rows
        if row.get("focus_state") == "Declining" or bool(row.get("break_recommended", False))
    ]

    summary.update({
        "avg_focus_score": float(np.mean(focus_scores)),
        "avg_focus_score_smooth": float(np.mean(smooth_scores)) if smooth_scores else np.nan,
        "peak_focus_score": float(peak_row["focus_score"]),
        "peak_focus_window_start_ts": float(peak_row["window_start_ts"]),
        "break_count": int(sum(bool(row.get("break_recommended", False)) for row in scored_rows)),
        "stable_window_ratio": float(len(stable_windows) / len(scored_rows)),
    })

    if decline_rows:
        decline_start = float(decline_rows[0]["window_start_ts"])
        summary["decline_onset_min"] = max((decline_start - session_start_ts) / 60.0, 0.0)

    return summary


def write_session_summary(summary, reports_dir):
    summary_path = os.path.join(reports_dir, f"session_{summary['session_id']}.json")
    summary["session_summary_path"] = summary_path

    with open(summary_path, "w", encoding="utf-8") as outfile:
        json.dump(_json_safe(summary), outfile, indent=2, allow_nan=False)

    return summary_path


def append_session_report(path, summary):
    row = {column: summary.get(column, np.nan) for column in SESSION_REPORT_COLUMNS}
    pd.DataFrame([row], columns=SESSION_REPORT_COLUMNS).to_csv(
        path, mode="a", header=False, index=False
    )


# ================= PROFILE UPDATE =================

def update_profile(profile, summary):
    completed = int(profile.get("sessions_completed", 0))

    previous_focus = profile.get("rolling_avg_focus_score")
    previous_decline = profile.get("rolling_avg_decline_onset_min")

    profile["sessions_completed"] = completed + 1
    profile["last_session_id"] = summary["session_id"]
    profile["last_session_summary_path"] = summary["session_summary_path"]

    if not pd.isna(summary["avg_focus_score"]):
        if previous_focus is None:
            profile["rolling_avg_focus_score"] = summary["avg_focus_score"]
        else:
            profile["rolling_avg_focus_score"] = (
                (previous_focus * completed) + summary["avg_focus_score"]
            ) / (completed + 1)

    if not pd.isna(summary["decline_onset_min"]):
        if previous_decline is None:
            profile["rolling_avg_decline_onset_min"] = summary["decline_onset_min"]
        else:
            profile["rolling_avg_decline_onset_min"] = (
                (previous_decline * completed) + summary["decline_onset_min"]
            ) / (completed + 1)

    rolling_focus = profile.get("rolling_avg_focus_score")
    if rolling_focus is not None:
        profile["personalized_break_threshold"] = float(
            np.clip(rolling_focus - 12.0, 45.0, 65.0)
        )

    return profile


# ================= EVALUATION =================

def build_evaluation_summary(session_reports_csv, self_reports_csv):
    reports_df = pd.read_csv(session_reports_csv)
    self_df = pd.read_csv(self_reports_csv)

    evaluation = {
        "sessions_recorded": int(len(reports_df)),
        "sessions_with_focus_scores": int(reports_df["avg_focus_score"].notna().sum()) if not reports_df.empty else 0,
        "sessions_with_self_reports": int(self_df["session_id"].nunique()),  # 🔥 FIXED
        "avg_focus_score_consistency_std": None,
        "avg_focus_score_consistency_cv": None,
        "self_report_focus_correlation": None,
    }

    scored_reports = reports_df.dropna(subset=["avg_focus_score"])

    if len(scored_reports) >= 2:
        std_value = float(scored_reports["avg_focus_score"].std())
        mean_value = float(scored_reports["avg_focus_score"].mean())

        evaluation["avg_focus_score_consistency_std"] = std_value

        if mean_value != 0:
            evaluation["avg_focus_score_consistency_cv"] = float((std_value / mean_value) * 100.0)

    # 🔥 IMPORTANT: handle multiple reports per session
    if not reports_df.empty and not self_df.empty:
        self_avg = self_df.groupby("session_id")["self_report_focus"].mean().reset_index()

        merged = reports_df.merge(self_avg, on="session_id", how="inner")

        # Handle column naming safely (fix for KeyError)

        # If self_report_focus column missing after merge, find it
        if "self_report_focus" not in merged.columns:
            for col in merged.columns:
                if "self_report_focus" in col:
                    merged["self_report_focus"] = merged[col]
                    break

        # Now safely drop NaNs
        merged = merged.dropna(subset=["avg_focus_score", "self_report_focus"])

        if len(merged) >= 2:
            evaluation["self_report_focus_correlation"] = float(
                merged["avg_focus_score"].corr(merged["self_report_focus"])
            )

    return evaluation


def write_evaluation_summary(path, evaluation):
    with open(path, "w", encoding="utf-8") as outfile:
        json.dump(_json_safe(evaluation), outfile, indent=2, allow_nan=False)


def load_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, "r", encoding="utf-8") as infile:
        return json.load(infile)