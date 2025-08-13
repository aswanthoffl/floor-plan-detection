import os, uuid, io
from flask import Flask, render_template, request, send_file, jsonify
from detectors.ocr_text import OCRLabelFinder
from detectors.door_detector import DoorDetector
from utils.imaging import read_image_from_file, draw_overlay
import cv2

UPLOAD_DIR = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024  # 25 MB

ocr = OCRLabelFinder()
detector = DoorDetector(weights_path=os.path.join('models', 'door_yolov8s.pt'))

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.post('/analyze')
def analyze():
    label = request.form.get('label', '').strip()
    f = request.files.get('file')
    if not f or not label:
        return jsonify({'error': 'Missing image or label'}), 400

    # Save upload for display
    uid = uuid.uuid4().hex
    in_path = os.path.join(UPLOAD_DIR, f'{uid}_input.png')
    f.save(in_path)
    img = read_image_from_file(in_path)

    labels, dbg = ocr.find_label(img, label)
    doors = detector.detect(img)

    overlay = draw_overlay(img, doors, labels)
    out_path = os.path.join(UPLOAD_DIR, f'{uid}_overlay.png')
    cv2.imwrite(out_path, overlay)

    return jsonify({
        'image_url': '/' + in_path.replace('\\','/'),
        'overlay_url': '/' + out_path.replace('\\','/'),
        'door_count': len(doors),
        'doors': doors,
        'labels_matched': labels,
        'debug': dbg,
    })

@app.get('/overlay')
def overlay_png():
    # Optional: return overlay by regenerating, but we already save PNG in /analyze
    return jsonify({'error': 'Use /analyze'}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)