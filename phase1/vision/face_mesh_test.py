# phase1/vision/face_mesh_test.py
#
# A manual smoke check: draws MediaPipe Face Mesh landmarks over the live
# webcam feed until ESC. Not an automated test, despite the name -- pytest's
# default discovery matches *_test.py, so everything here stays behind the
# __main__ guard. Without it, importing this module opens the camera and blocks
# in the loop below, which would hang a bare `pytest` run indefinitely.
import cv2
import mediapipe as mp


def main() -> None:
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("could not open the default camera (index 0)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    for lm in face_landmarks.landmark:
                        h, w, _ = frame.shape
                        x, y = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            cv2.imshow("Face Mesh", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
