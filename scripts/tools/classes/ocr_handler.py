import cv2
import numpy as np
import time
import queue
import traceback

# --- CHOOSE ENGINE HERE ---
# PaddleOCR is generally 3x faster and more accurate for numbers/labels than EasyOCR
USE_PADDLE = True 

if USE_PADDLE:
    from paddleocr import PaddleOCR
else:
    import easyocr

def initialize_ocr(gpu=False):
    """Initializes the OCR engine based on configuration."""
    if USE_PADDLE:
        print("[OCR] Initializing PaddleOCR...")
        # use_angle_cls=True handles rotated text (common on rolling bottles)
        # lang='en' covers numbers and basic latin chars
        return PaddleOCR(use_angle_cls=True, lang='en', show_log=False, use_gpu=gpu)
    else:
        print("[OCR] Initializing EasyOCR...")
        # 'english_g2' is a lightweight model
        return easyocr.Reader(['en'], gpu=gpu, recog_network='english_g2')

def preprocess_for_metallic_surface(image_array):
    """
    Specific preprocessing for metallic/curved surfaces (Gas Bottles).
    Avoids hard binarization which confuses DL models on rusty surfaces.
    """
    if image_array is None or image_array.size == 0:
        return image_array

    # 1. Convert to Gray
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array

    # 2. Add Padding (Crucial: OCR fails if text touches the edge)
    gray = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    # 3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Improves local contrast (text vs metal) without amplifying noise like rust
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 4. Sharpening (Unsharp Masking) - Helps with stamped/faded text
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 3.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

    # Convert back to BGR as most OCR engines expect 3 channels
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

def run_inference(engine, img):
    """Unified inference call for Paddle or EasyOCR"""
    detected_text = []
    
    try:
        if USE_PADDLE:
            # cls=True detects rotation (180/90 degrees)
            result = engine.ocr(img, cls=True)
            # Paddle structure: result = [[[[box], [text, conf]], ...]]
            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    conf = line[1][1]
                    if conf > 0.5: # Confidence threshold
                        detected_text.append(text)
        else:
            # EasyOCR
            # allowlist makes it stricter, but for "Propane" + "1995" mixed, it's safer to leave None
            results = engine.readtext(img, detail=1, min_size=10, contrast_ths=0.3, adjust_contrast=0.5)
            for (bbox, text, prob) in results:
                if prob > 0.4:
                    detected_text.append(text)

    except Exception as e:
        print(f"[OCR INFERENCE ERROR] {e}")

    return " ".join(detected_text)

def process_worker(input_queue, output_queue, ready_event):
    """
    Worker process: Consumes ROIs, runs OCR, puts results.
    """
    try:
        # Initialize OCR locally in the process
        ocr_engine = initialize_ocr(gpu=False) # Keep False if sharing GPU with YOLO, else True
        print(f"[OCR WORKER] Engine loaded. PID: {id(ocr_engine)}")
    except Exception as e:
        print(f"[OCR WORKER CRITICAL] Failed to load engine: {e}")
        ocr_engine = None

    ready_event.set()

    while True:
        try:
            task = input_queue.get()
            if task == "STOP":
                break
            
            ocr_id, roi_small = task
            
            if ocr_engine is None or roi_small is None or roi_small.size == 0:
                output_queue.put((ocr_id, ""))
                continue

            # --- 1. Fast Path: Standard Preprocessing ---
            # Try raw image first (sometimes preprocessing hurts clean labels)
            result_text = run_inference(ocr_engine, roi_small)

            # --- 2. Slow Path: Heavy Preprocessing ---
            # If result is empty or too short (garbage), try enhanced image
            if len(result_text) < 3: 
                processed_img = preprocess_for_metallic_surface(roi_small)
                result_text_2 = run_inference(ocr_engine, processed_img)
                
                # If the second try found more text, use it
                if len(result_text_2) > len(result_text):
                    result_text = result_text_2

            # --- 3. Cleaning ---
            # Remove very short junk (e.g., single char 'I' or 'l' often noise)
            cleaned = result_text.strip()
            
            # (Optional) filtering logic: 
            # If you ONLY expect years and weights, you could check for digits here.
            # But since you use Gemini later, we just pass the raw text.

            output_queue.put((ocr_id, cleaned))

        except Exception as e:
            print(f"[OCR WORKER] Error processing task: {e}")
            traceback.print_exc()