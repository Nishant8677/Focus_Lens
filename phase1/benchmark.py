import os
import sys
import time
import json
import argparse
import psutil
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VISION_DIR = os.path.join(BASE_DIR, "vision")
sys.path.insert(0, VISION_DIR)

from ear_utils import compute_ear, LEFT_EYE, RIGHT_EYE
from blink_utils import BlinkDetector
from head_pose_utils import get_head_pose
from model_utils import predict_focus, load_model
from vision_logger import build_baseline

def run_benchmark(source=0, num_frames=200, model_path=None):
    results = {
        "system_metrics": {
            "cpu_percent": [],
            "memory_percent": [],
            "frame_processing_time": [],
            "inference_latency": []
        },
        "computer_vision_metrics": {
            "face_detection_success_rate": 0.0,
            "landmark_extraction_success_rate": 0.0,
            "dropped_frames": 0,
            "tracking_stability": 0.0,
            "average_landmarks_detected": 0.0
        },
        "measurements": {
            "face_detection_fps": 0.0,
            "processing_fps": 0.0,
            "prediction_latency": 0.0,
            "feature_extraction_latency": 0.0,
            "session_startup_time": 0.0,
            "calibration_time": 0.0
        }
    }
    
    t_start_startup = time.time()
    
    import mediapipe as mp
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True
    )
    
    blink_detector = BlinkDetector(0.22)
    if model_path is None:
        model_path = os.path.join(BASE_DIR, "data", "model.pkl")
        
    model_bundle = load_model(model_path)
    
    cap = None
    is_image = False
    img_frame = None
    if isinstance(source, str) and (source.endswith('.png') or source.endswith('.jpg')):
        is_image = True
        img_frame = cv2.imread(source)
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
        if cap is not None and not cap.isOpened() and isinstance(source, int):
            cap = cv2.VideoCapture(source)
        
    t_end_startup = time.time()
    results["measurements"]["session_startup_time"] = t_end_startup - t_start_startup
    
    # Calibration simulation
    t_cal_start = time.time()
    synth_cal_state = {
        "ears": np.random.uniform(0.1, 0.4, 1200).tolist(),
        "blink_durations": np.random.uniform(0.05, 0.3, 30).tolist(),
        "perclos": np.random.uniform(0.0, 0.2, 1200).tolist(),
        "head_movement": np.random.uniform(0.0, 10.0, 1200).tolist()
    }
    build_baseline(synth_cal_state)
    results["measurements"]["calibration_time"] = time.time() - t_cal_start
    
    frame_count = 0
    face_found_count = 0
    
    face_det_times = []
    feat_extr_times = []
    inf_times = []
    frame_proc_times = []
    landmarks_counts = []
    
    process = psutil.Process(os.getpid())
    process.cpu_percent(interval=None)
    
    print(f"[INFO] Starting benchmark with source {source} for {num_frames} frames...")
    
    t_total_proc_start = time.time()
    
    while frame_count < num_frames:
        t_frame_start = time.time()
        
        if is_image:
            frame = img_frame.copy() if img_frame is not None else None
            ret = frame is not None
        else:
            ret, frame = cap.read()
            if not ret and isinstance(source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
        
        if not ret:
            results["computer_vision_metrics"]["dropped_frames"] += 1
            frame_count += 1
            continue
            
        frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        t_fd_start = time.time()
        mp_results = face_mesh.process(rgb)
        face_det_times.append(time.time() - t_fd_start)
        
        if mp_results.multi_face_landmarks:
            face_found_count += 1
            face = mp_results.multi_face_landmarks[0]
            landmarks_counts.append(len(face.landmark))
            
            h, w, _ = frame.shape
            
            t_fe_start = time.time()
            ear = (compute_ear(face.landmark, LEFT_EYE, w, h) + compute_ear(face.landmark, RIGHT_EYE, w, h)) / 2
            blink, blink_dur = blink_detector.update(ear)
            pitch, yaw = get_head_pose(face.landmark, (h, w))
            feat_extr_times.append(time.time() - t_fe_start)
            
            t_inf_start = time.time()
            feats = {
                "avg_ear": ear,
                "avg_blink_duration": blink_dur,
                "window_perclos": 0.05,
                "head_movement_variance": 0.0
            }
            predict_focus(feats, model_path, "")
            inf_times.append(time.time() - t_inf_start)
        else:
            results["computer_vision_metrics"]["dropped_frames"] += 1
            
        t_frame_end = time.time()
        frame_proc_times.append(t_frame_end - t_frame_start)
        
        if frame_count % 5 == 0:
            results["system_metrics"]["cpu_percent"].append(process.cpu_percent(interval=None))
            results["system_metrics"]["memory_percent"].append(process.memory_percent())
            
    t_total_proc_end = time.time()
    
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    
    if face_found_count > 0:
        results["computer_vision_metrics"]["face_detection_success_rate"] = face_found_count / frame_count
        results["computer_vision_metrics"]["landmark_extraction_success_rate"] = face_found_count / frame_count
        results["computer_vision_metrics"]["average_landmarks_detected"] = float(np.mean(landmarks_counts))
        results["computer_vision_metrics"]["tracking_stability"] = face_found_count / frame_count
        
        results["measurements"]["face_detection_fps"] = 1.0 / np.mean(face_det_times) if np.mean(face_det_times) > 0 else 0
        results["measurements"]["feature_extraction_latency"] = float(np.mean(feat_extr_times))
        results["measurements"]["prediction_latency"] = float(np.mean(inf_times))
    
    if frame_count > 0:
        results["measurements"]["processing_fps"] = frame_count / (t_total_proc_end - t_total_proc_start)
        
    results["system_metrics"]["frame_processing_time"] = frame_proc_times
    results["system_metrics"]["inference_latency"] = inf_times
    
    out_path = os.path.join(BASE_DIR, "benchmark_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"[INFO] Benchmark complete. Results saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="Video source (0 for webcam or file path)")
    parser.add_argument("--frames", type=int, default=200, help="Number of frames to benchmark")
    args = parser.parse_args()
    
    source = int(args.source) if str(args.source).isdigit() else args.source
    run_benchmark(source, args.frames)
