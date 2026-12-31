import numpy as np
from ultralytics import YOLO


def load_model(path="yolo26n-pose.pt"):
    return YOLO(path)

def detect_pose(model, frame, imgsz=960, conf=0.25, track=True):
    if track:
        results = model.track(frame, persist=True, imgsz=imgsz, conf=conf, verbose=False)
    else:
        results = model(frame, imgsz=imgsz, conf=conf, verbose=False)

    r = results[0]
    annotated = r.plot(conf=False, labels=False)

    orang = []
    if r.keypoints is None or len(r.keypoints) == 0:
        return annotated, orang
    xy = r.keypoints.xy.cpu().numpy()
    kc = r.keypoints.conf
    kc = kc.cpu().numpy() if kc is not None else np.ones(xy.shape[:2], dtype=float)
    kotak = r.boxes.xyxy.cpu().numpy()
    ids = r.boxes.id
    ids = ids.int().cpu().tolist() if ids is not None else [None] * len(xy)

    for i in range(len(xy)):
        orang.append({"id": ids[i], "kp": xy[i], "conf": kc[i], "box": kotak[i]})
    return annotated, orang