from ultralytics import YOLO
import numpy as np
from typing import List, Dict

class DoorDetector:
    def __init__(self, weights_path: str, imgsz: int = 1280):
        self.model = YOLO(weights_path)
        self.imgsz = imgsz

    def detect(self, img_bgr: np.ndarray, conf: float = 0.35, iou: float = 0.45) -> List[Dict]:
        res = self.model.predict(img_bgr, imgsz=self.imgsz, conf=conf, iou=iou, verbose=False)[0]
        doors = []
        for b in res.boxes:
            x1, y1, x2, y2 = map(float, b.xyxy[0])
            doors.append({'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(b.conf[0])})
        return doors