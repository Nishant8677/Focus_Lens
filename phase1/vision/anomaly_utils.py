import numpy as np


FEATURE_NAMES = [
    "avg_ear",
    "avg_blink_duration",
    "window_perclos",
    "head_movement_variance",
]
Z_SCORE_CAP = 3.0

FOCUS_STATE_THRESHOLDS = [
    (85.0, "Peak"),
    (60.0, "Stable"),
    (35.0, "Fluctuating"),
    (0.0, "Declining"),
]


class FocusStabilityAnalyzer:
    def __init__(self, warmup_windows=5, deviation_threshold=2.5):
        self.warmup_windows = warmup_windows
        self.deviation_threshold = deviation_threshold
        self.training_rows = []
        self.mean = None
        self.std = None
        self.is_trained = False

    def _to_vector(self, row):
        values = np.array([float(row[name]) for name in FEATURE_NAMES], dtype=float)
        # Blink duration and head movement are heavy-tailed in practice.
        values[1] = np.log1p(max(values[1], 0.0))
        values[3] = np.log1p(max(values[3], 0.0))
        return values

    def _is_valid_vector(self, x):
        return np.all(np.isfinite(x))

    def _fit(self):
        train_x = np.array(self.training_rows, dtype=float)
        self.mean = np.mean(train_x, axis=0)
        self.std = np.std(train_x, axis=0)
        self.std = np.where(self.std < 1e-6, 1e-6, self.std)
        self.is_trained = True

    def _focus_state(self, focus_score):
        for threshold, label in FOCUS_STATE_THRESHOLDS:
            if focus_score >= threshold:
                return label
        return "Declining"

    def warm_start(self, rows):
        for row in rows:
            try:
                x = self._to_vector(row)
            except (KeyError, TypeError, ValueError):
                continue

            if self._is_valid_vector(x):
                self.training_rows.append(x)

        if len(self.training_rows) >= self.warmup_windows:
            self._fit()

    def update(self, row):
        x = self._to_vector(row)

        empty_result = {
            "model_ready": False,
            "anomaly_score": np.nan,
            "focus_deviation_score": np.nan,
            "focus_score": np.nan,
            "focus_state": "",
            "decline_flag": False,
        }

        if not self._is_valid_vector(x):
            return empty_result

        if not self.is_trained:
            self.training_rows.append(x)

            if len(self.training_rows) >= self.warmup_windows:
                self._fit()

            return empty_result

        z = np.abs((x - self.mean) / self.std)
        z = np.clip(z, 0.0, Z_SCORE_CAP)
        anomaly_score = float(np.mean(z))
        focus_deviation_score = float(
            np.clip((anomaly_score / self.deviation_threshold) * 100.0, 0, 100)
        )
        focus_score = float(np.clip(100.0 - focus_deviation_score, 0, 100))
        focus_state = self._focus_state(focus_score)
        decline_flag = anomaly_score >= self.deviation_threshold

        return {
            "model_ready": True,
            "anomaly_score": anomaly_score,
            "focus_deviation_score": focus_deviation_score,
            "focus_score": focus_score,
            "focus_state": focus_state,
            "decline_flag": decline_flag,
        }
