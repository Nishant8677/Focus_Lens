import cv2
import numpy as np

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),            # Nose tip
    (0.0, -330.0, -65.0),       # Chin
    (-225.0, 170.0, -135.0),    # Left eye corner
    (225.0, 170.0, -135.0),     # Right eye corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0)    # Right mouth corner
])

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

def get_head_pose(landmarks, image_size):
    h, w = image_size

    image_points = np.array([
        (landmarks[i].x * w, landmarks[i].y * h)
        for i in LANDMARK_IDS
    ], dtype="double")

    focal_length = w
    center = (w / 2, h / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    sy = (rotation_matrix[0, 0]**2 + rotation_matrix[1, 0]**2) ** 0.5
    pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
    yaw = np.arctan2(-rotation_matrix[2, 0], sy)

    return np.degrees(pitch), np.degrees(yaw)
