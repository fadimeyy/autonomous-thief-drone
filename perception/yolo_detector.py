from ultralytics import YOLO
from tracking.track import Detection
from config.config import CONFIG

class PerceptionModule:
    def __init__(self):
        self.model = YOLO(CONFIG.YOLO_MODEL)

    def detect(self, frame):
        results = self.model(frame, conf=CONFIG.CONFIDENCE_THRESHOLD, classes=[0], verbose=False)
        detections = []

        for r in results:
            if r.boxes is None: continue
            for box in r.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cx = (x1+x2)/2
                cy = (y1+y2)/2
                detections.append(Detection((x1,y1,x2,y2),(cx,cy),float(box.conf[0])))

        return detections
