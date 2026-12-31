import cv2


def open_cam(camera_index: int | str = 0):
    camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        raise RuntimeError("Camera tidak ditemukan.")

    return camera

def read_frame(camera):
    ret, frame = camera.read()

    if not ret:
        return None

    return frame
    
def release_camera(camera):
    camera.release()
    cv2.destroyAllWindows()