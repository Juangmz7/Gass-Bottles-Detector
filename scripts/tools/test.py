import easyocr
import cv2
import matplotlib.pyplot as plt

# --- 1. Configuration ---
IMAGE_PATH = 'scripts/tools/image.png'  # Change this to your image
# Specify 'en' for English. Add other languages if needed, e.g., ['en', 'fr']
reader = easyocr.Reader(['en'], gpu=True) # Set gpu=False if you don't have a CUDA GPU

# --- 2. Run OCR ---
# The 'detail=1' provides full output (bbox, text, prob). 'detail=0' gives only text.
results = reader.readtext(IMAGE_PATH, detail=1)

# --- 3. Process and Display Results ---
print(f"Found {len(results)} text blocks:")

# Load the image with OpenCV to draw on it
image = cv2.imread(IMAGE_PATH)

for (bbox, text, prob) in results:
    # bbox is a list of 4 (x, y) coordinates
    # Unpack the coordinates
    (tl, tr, br, bl) = bbox
    # Cast to integers
    tl = (int(tl[0]), int(tl[1]))
    br = (int(br[0]), int(br[1]))

    # Print the detected text and confidence
    print(f"- Text: '{text}', Confidence: {prob:.4f}")

    # Draw the bounding box on the image
    # We use 'tl' (top-left) and 'br' (bottom-right) for cv2.rectangle
    cv2.rectangle(image, tl, br, (0, 255, 0), 2) # Green box
    
    # Put the text and probability on the image
    label = f"{text} ({prob:.2f})"
    cv2.putText(image, label, (tl[0], tl[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# Save or display the result
output_image_path = 'result_easyocr.jpg'
cv2.imwrite(output_image_path, image)
print(f"\nSaved results to {output_image_path}")

# Display the image (optional, works well in notebooks)
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title('EasyOCR Results')
plt.axis('off')
plt.show()