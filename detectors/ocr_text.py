from paddleocr import PaddleOCR
import numpy as np
from typing import List, Dict, Tuple
from utils.imaging import to_gray, enhance_contrast

class OCRLabelFinder:
    def __init__(self):
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')

    def find_label(self, img_bgr: np.ndarray, target: str):
        g = to_gray(img_bgr)
        enh = enhance_contrast(g)
        result = self.ocr.ocr(enh, cls=True)
        matches: List[Dict] = []
        token_count = 0
        if result and result[0]:
            for poly, (txt, score) in result[0]:
                token_count += 1
                t = txt.strip()
                if t.lower() == target.lower():
                    matches.append({
                        'text': t,
                        'polygon': [(float(x), float(y)) for x, y in poly],
                        'score': float(score)
                    })
        return matches, {'ocr_token_count': token_count}