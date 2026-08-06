# phase1/vision/camera_test.py
#
# A manual smoke check: opens the default webcam and shows the raw feed until
# ESC. Not an automated test, despite the name -- pytest's default discovery
# matches *_test.py, so everything here stays behind the __main__ guard. Without
# it, merely importing this module opens the camera and blocks in the loop
# below, which would hang a bare `pytest` run in this repository indefinitely.
import cv2


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("could not open the default camera (index 0)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("Webcam Test", frame)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
