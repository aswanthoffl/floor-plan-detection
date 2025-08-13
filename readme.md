# FloorPlan Analyzer — Flask
Upload a floor plan image, enter a label (e.g., STR), get highlighted matches and door symbol count.

## Setup
1) Install requirements, place trained YOLO weights in `models/door_yolov8s.pt`.
2) Run `flask run` or `python app.py`.

## Training
Train a single-class YOLOv8 detector for `door_symbol` externally and drop weights into `models/`.

### Minimal YOLO training

pip install ultralytics
