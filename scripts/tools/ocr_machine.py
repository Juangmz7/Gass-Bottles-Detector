import easyocr
import cv2
import matplotlib.pyplot as plt
import time

def initialize_reader(lang_list=['en'], use_gpu=True):
    print("Initializing EasyOCR Reader...")
    try:
        # Recog_network 'english_g2' is often lighter/faster
        reader = easyocr.Reader(lang_list, gpu=use_gpu, recog_network='english_g2') 
    except Exception as e:
        print(f"Error initializing GPU reader: {e}")
        reader = easyocr.Reader(lang_list, gpu=False)
    return reader

def detect_and_draw_on_array(image_array, ocr_reader, min_confidence=0.5, allowlist=None):
    # 1. Get results from EasyOCR
    results = ocr_reader.readtext(image_array, detail=1, allowlist=allowlist)

    # 2. Collect valid detections in a list
    valid_texts = []

    for (bbox, text, prob) in results:
        if prob >= min_confidence:
            # Optional: Clean the text slightly before adding
            clean_text = text.strip()
            if clean_text:
                valid_texts.append(clean_text)
    
    # 3. JOIN them with a space
    # This ensures "10KG" and "PROPANE" become "10KG PROPANE"
    total_characters = " ".join(valid_texts)
        
    return total_characters

def preprocess_for_ocr(image_array):
    """
    Applies robust pre-processing for text on metallic/dirty surfaces.
    """
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_array

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)

    thresh = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )

    result_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    return result_bgr


def process_worker(input_queue, output_queue, ready_event):
    """
    Worker process: initialize OCR reader locally, read (ocr_id, roi_small) tasks.
    """
    try:
        # Initializing reader
        reader = initialize_reader(lang_list=['en'], use_gpu=False)
    except Exception as e:
        print(f"[OCR worker] failed to initialize reader: {e}")
        reader = None

    ready_event.set()

    while True:
        task = input_queue.get()
        if task == "STOP":
            break
        
        ocr_id, roi_small = task
        
        cleaned = "" 

        try:
            if reader is not None and roi_small is not None:
                
                # === CHANGE HERE: Set allowed to None to detect EVERYTHING ===
                allowed = None 
                
                ocr_raw = ""
                
                # 1. Try Standard Preprocessing
                try:
                    ocr_raw = detect_and_draw_on_array(roi_small, reader, min_confidence=0.3, allowlist=allowed)
                except Exception:
                    ocr_raw = ""

                # 2. If that fails, try Heavy Preprocessing
                if not ocr_raw or len(ocr_raw) < 2: 
                     try:
                        pre = preprocess_for_ocr(roi_small) 
                        ocr_raw = detect_and_draw_on_array(pre, reader, min_confidence=0.3, allowlist=allowed)
                     except Exception:
                        pass
                
                cleaned = (ocr_raw or "").strip()
                
                # Debug print
                # if cleaned:
                    #  print(f"[OCR worker] OCR result for ID {ocr_id}: '{cleaned}'")
                
                output_queue.put((ocr_id, cleaned))
                
        except Exception as e:
            print(f"[OCR worker] Exception ID {ocr_id}: {e}")