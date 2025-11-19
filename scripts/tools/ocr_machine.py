import easyocr
import cv2
import matplotlib.pyplot as plt


def initialize_reader(lang_list=['en'], use_gpu=True):
    # --- 1. Initialize Reader ONCE ---
    # This is the "heavy" object, do this at the start of your script
    print("Initializing EasyOCR Reader (this may take a moment)...")
    try:
        reader = easyocr.Reader(lang_list, gpu=use_gpu) 
    except Exception as e:
        print(f"Error initializing GPU reader: {e}")
        print("Falling back to CPU. Set use_gpu=False if you don't have a CUDA-enabled GPU.")
        reader = easyocr.Reader(lang_list, gpu=False)
    print("Reader initialized.")
    return reader

def detect_and_draw_on_array(image_array, ocr_reader, min_confidence=0.5):
    # Pass the numpy array directly to readtext
    results = ocr_reader.readtext(image_array, detail=1)

    total_characters = ""

    drawn_results = 0
    for (bbox, text, prob) in results:
        
        # --- Filter by confidence ---
        if prob >= min_confidence:
            drawn_results += 1
            
            # Unpack the coordinates
            (tl, tr, br, bl) = bbox
            # Cast to integers
            tl = (int(tl[0]), int(tl[1]))
            br = (int(br[0]), int(br[1]))

            # Print the detected text and confidence
            # print(f"- Text: '{text}', Confidence: {prob:.4f}")
            total_characters += text
        

    # print(f"\nDrew {drawn_results} boxes with confidence >= {min_confidence}.")
    
    # --- 4. Return the new image array ---
    return total_characters

def preprocess_for_ocr(image_array):
    """
    Applies pre-processing to an image array to enhance faint text.
    Returns a new, pre-processed NumPy array.
    """
    print("Applying pre-processing (CLAHE)...")
    
    # 1. Convert to Grayscale
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)

    # 2. Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)
    
    # 3. Convert back to BGR
    enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
    
    # Save a debug image to see what the model is "seeing"
    cv2.imwrite('debug_preprocessed_image.jpg', enhanced_bgr)

    return enhanced_bgr





def process_worker(input_queue, ready_event):
    """
    Worker process: initialize OCR reader locally, read (ocr_id, roi_small) tasks,
    run OCR, extract year and put (ocr_id, year) on output_queue.
    """
    try:
        from ocr_machine import initialize_reader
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
        result = None
        try:
            if reader is not None and roi_small is not None:
                try:
                    ocr_raw = detect_and_draw_on_array(roi_small, reader, min_confidence=0.3)
                except Exception:
                    try:
                        pre = preprocess_for_ocr(roi_small)
                        ocr_raw = detect_and_draw_on_array(pre, reader, min_confidence=0.3)
                    except Exception:
                        ocr_raw = ""

                cleaned = (ocr_raw or "").strip()
                # print(f"[OCR worker] OCR raw result: '{cleaned}'")
                return (ocr_id, cleaned)
        except Exception:
            result = None
            print(f"[OCR worker] Exception during OCR processing for ID {ocr_id}.")




