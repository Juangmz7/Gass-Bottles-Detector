# ocr_handler.py
from paddleocr import PaddleOCR
import cv2
import numpy as np

# Initialize PaddleOCR once (MUY importante para que no tarde 4 sec cada vez)
try:
    _ocr = PaddleOCR(
        use_angle_cls=True, 
        lang='en', 
        show_log=False
    )
    print("[OCR] PaddleOCR loaded successfully.")
except Exception as e:
    print(f"[OCR ERROR] Could not load PaddleOCR: {e}")
    _ocr = None


def detect_text_in_frame(frame_bgr):
    """
    Detect text from a BGR image (OpenCV).
    Returns:
        text (str): joined detected text
    """

    if _ocr is None:
        return ""

    try:
        # PaddleOCR works directly with BGR or RGB numpy arrays
        result = _ocr.ocr(frame_bgr, cls=True)

        extracted = []
        if result:
            for line in result:
                # line = [ [ box coords ], (text, confidence) ]
                text = line[1][0] if line and len(line) > 1 else ""
                if text.strip():
                    extracted.append(text.strip())

        return " ".join(extracted) if extracted else ""

    except Exception as e:
        print(f"[OCR ERROR during processing]: {e}")
        return ""
