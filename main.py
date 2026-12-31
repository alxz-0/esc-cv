import cv2

from src import detect_pose, load_model, open_cam, read_frame, release_camera

model = load_model()
camera = open_cam()

try:
    while True:
        frame = read_frame(camera)
        if frame is None:
            break

        annotated, keypoints = detect_pose(model, frame)
        cv2.imshow("Prapatan Telkom - ESC Camera", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    release_camera(camera)