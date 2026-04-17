"""
Experimental LSTM module for temporal focus modeling.

Due to limited labeled data, this module is not used in the main pipeline.
The production path remains the RandomForest-based model in model_utils.py.
Run this file manually only when you want to experiment with sequence models.
"""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "data"))
DEFAULT_WINDOW_CSV_PATH = os.path.join(DATA_DIR, "window_metrics.csv")
DEFAULT_MODEL_PATH = os.path.join(DATA_DIR, "lstm_model.pth")

FEATURE_COLUMNS = [
    "avg_ear",
    "avg_blink_duration",
    "window_perclos",
    "head_movement_variance",
    "blink_rate_variability",
    "ear_trend",
    "time_since_last_blink",
]

SEQUENCE_LENGTH = 5
MIN_SEQUENCES = 10


if nn is not None:
    class FocusLSTM(nn.Module):
        def __init__(self, input_size, hidden_size=32, num_layers=1):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
            )
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            output, _ = self.lstm(x)
            last_hidden = output[:, -1, :]
            return self.fc(last_hidden).squeeze(-1)
else:
    FocusLSTM = None


def _target_from_rows(df):
    if "self_report_focus" in df.columns:
        labels = pd.to_numeric(df["self_report_focus"], errors="coerce")
        if labels.notna().any():
            return (labels * 20.0).clip(0, 100)

    if "focus_score" in df.columns:
        return pd.to_numeric(df["focus_score"], errors="coerce").clip(0, 100)

    return pd.Series(np.nan, index=df.index)


def build_lstm_sequences(window_csv_path, sequence_length=SEQUENCE_LENGTH):
    if not os.path.exists(window_csv_path):
        return None, None, None

    df = pd.read_csv(window_csv_path)
    if df.empty or "session_id" not in df.columns:
        return None, None, None

    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        for col in missing_features:
            df[col] = np.nan

    df["target_focus_score"] = _target_from_rows(df)
    df["window_start_ts"] = pd.to_numeric(df.get("window_start_ts"), errors="coerce")
    df = df.dropna(subset=["session_id", "window_start_ts", "target_focus_score"])
    df = df.sort_values(["session_id", "window_start_ts"])

    if df.empty:
        return None, None, None

    feature_df = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    feature_df = feature_df.fillna(feature_df.median(numeric_only=True)).fillna(0.0)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_df)
    df_scaled = df[["session_id", "target_focus_score"]].copy()
    for idx, feature in enumerate(FEATURE_COLUMNS):
        df_scaled[feature] = scaled_features[:, idx]

    sequences = []
    labels = []

    for _, session_df in df_scaled.groupby("session_id"):
        session_features = session_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        session_labels = session_df["target_focus_score"].to_numpy(dtype=np.float32)

        if len(session_df) < sequence_length:
            continue

        for end_idx in range(sequence_length, len(session_df) + 1):
            start_idx = end_idx - sequence_length
            sequences.append(session_features[start_idx:end_idx])
            labels.append(session_labels[end_idx - 1])

    if not sequences:
        return None, None, None

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.float32), scaler


def train_lstm_model(window_csv_path=DEFAULT_WINDOW_CSV_PATH, model_save_path=DEFAULT_MODEL_PATH):
    if torch is None:
        print("[LSTM] PyTorch is not installed. Install torch to run this experiment.")
        return None

    x, y, scaler = build_lstm_sequences(window_csv_path)
    if x is None or y is None:
        print("[LSTM] No valid sequence data found.")
        return None

    if len(x) < MIN_SEQUENCES:
        print(f"[LSTM] Skipping training: {len(x)} sequences found, {MIN_SEQUENCES} required.")
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FocusLSTM(input_size=len(FEATURE_COLUMNS)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    dataset = TensorDataset(torch.tensor(x), torch.tensor(y))
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model.train()
    for epoch in range(15):
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)

        avg_loss = total_loss / len(dataset)
        print(f"[LSTM] Epoch {epoch + 1:02d}/15 - loss: {avg_loss:.4f}")

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_columns": FEATURE_COLUMNS,
        "sequence_length": SEQUENCE_LENGTH,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "training_sequences": int(len(x)),
        "target": "focus_score",
    }, model_save_path)

    print(f"[LSTM] Model saved to {model_save_path}")
    return model


def _sequence_to_array(sequence):
    if isinstance(sequence, pd.DataFrame):
        return sequence[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    if isinstance(sequence, list) and sequence and isinstance(sequence[0], dict):
        return np.array(
            [[row.get(feature, 0.0) for feature in FEATURE_COLUMNS] for row in sequence],
            dtype=np.float32,
        )

    return np.array(sequence, dtype=np.float32)


def predict_lstm(sequence, model_path=DEFAULT_MODEL_PATH):
    if torch is None:
        raise RuntimeError("PyTorch is not installed. Cannot run LSTM inference.")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"LSTM model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location="cpu")
    sequence_length = checkpoint["sequence_length"]
    feature_columns = checkpoint["feature_columns"]

    if feature_columns != FEATURE_COLUMNS:
        raise ValueError("Feature columns in checkpoint do not match this module.")

    x = _sequence_to_array(sequence)
    if x.shape != (sequence_length, len(FEATURE_COLUMNS)):
        raise ValueError(
            f"Expected sequence shape {(sequence_length, len(FEATURE_COLUMNS))}, got {x.shape}"
        )

    scaler_mean = np.array(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(checkpoint["scaler_scale"], dtype=np.float32)
    scaler_scale = np.where(scaler_scale < 1e-6, 1.0, scaler_scale)
    x = (x - scaler_mean) / scaler_scale

    model = FocusLSTM(input_size=len(FEATURE_COLUMNS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        tensor_x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        prediction = model(tensor_x).item()

    return float(np.clip(prediction, 0, 100))


def generate_predictions_csv(window_csv_path=DEFAULT_WINDOW_CSV_PATH,
                             model_path=DEFAULT_MODEL_PATH,
                             output_path=None):
    """Generate LSTM predictions for all windows and save to CSV."""
    if torch is None:
        print("[LSTM] PyTorch is not installed.")
        return

    if not os.path.exists(model_path):
        print("[LSTM] No trained model found. Run training first.")
        return

    if output_path is None:
        output_path = os.path.join(DATA_DIR, "lstm_predictions.csv")

    df = pd.read_csv(window_csv_path)
    if df.empty or "session_id" not in df.columns:
        print("[LSTM] No window data available.")
        return

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    df["window_start_ts"] = pd.to_numeric(df.get("window_start_ts"), errors="coerce")
    df = df.dropna(subset=["session_id", "window_start_ts"])
    df = df.sort_values(["session_id", "window_start_ts"])

    feature_vals = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    feature_vals = feature_vals.fillna(feature_vals.median(numeric_only=True)).fillna(0.0)

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    scaler_mean = np.array(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(checkpoint["scaler_scale"], dtype=np.float32)
    scaler_scale = np.where(scaler_scale < 1e-6, 1.0, scaler_scale)
    seq_len = checkpoint["sequence_length"]

    model = FocusLSTM(input_size=len(FEATURE_COLUMNS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []

    for session_id, group in df.groupby("session_id"):
        feats = feature_vals.loc[group.index].to_numpy(dtype=np.float32)
        timestamps = group["window_start_ts"].values

        if len(group) < seq_len:
            continue

        for end_idx in range(seq_len, len(group) + 1):
            x = feats[end_idx - seq_len : end_idx]
            x = (x - scaler_mean) / scaler_scale

            with torch.no_grad():
                tensor_x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
                score = model(tensor_x).item()

            predictions.append({
                "session_id": session_id,
                "window_start_ts": float(timestamps[end_idx - 1]),
                "lstm_focus_score": float(np.clip(score, 0, 100)),
            })

    if not predictions:
        print("[LSTM] No predictions generated (not enough windows per session).")
        return

    result_df = pd.DataFrame(
        predictions, columns=["session_id", "window_start_ts", "lstm_focus_score"]
    )
    result_df.to_csv(output_path, index=False)
    print(f"[LSTM] Saved {len(result_df)} predictions to {output_path}")


if __name__ == "__main__":
    trained = train_lstm_model()
    if trained is not None:
        generate_predictions_csv()
