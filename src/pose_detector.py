import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results
from typing import cast
import torch

def to_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.cpu().numpy()

    return np.asanyarray(data)

def load_model(path="yolo26n-pose.pt"):
    return YOLO(path)

model = load_model()  # Load the model once at the module level to avoid reloading it for every frame

def detect_pose(frame):
    if frame is None:
        return None

    results = cast(list[Results], model.predict(frame, imgsz=960, conf=0.25, verbose=False))

    detected_people = []

    for result in results:
        keypoints = result.keypoints

        if keypoints is None or keypoints.conf is None:
            continue

        kp_data = to_numpy(keypoints.xy)
        conf_data = to_numpy(keypoints.conf)
        boxes = result.boxes

        if boxes is None:
            continue 

        box_data = to_numpy(boxes.xyxy)

        for person_id in range(len(box_data)):
            detected_people.append({
                "id": person_id,
                "kp": kp_data[person_id],
                "conf": conf_data[person_id],
                "box": box_data[person_id]
            })
    
    return detected_people
