import cv2, numpy as np

def read_image_from_file(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Invalid image')
    return img

def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)

def draw_overlay(img: np.ndarray, doors, labels):
    out = img.copy()
    for d in doors:
        x, y, w, h = map(int, d['bbox'])
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 200, 0), 2)
    for l in labels:
        poly = np.array(l['polygon'], dtype=np.int32)
        cv2.polylines(out, [poly], True, (0, 0, 200), 2)
        x, y = poly[0]
        cv2.putText(out, l['text'], (int(x), int(y)-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,200), 1)
    return out