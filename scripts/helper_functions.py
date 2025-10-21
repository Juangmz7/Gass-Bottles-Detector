import csv
import cv2

def get_dominant_color(roi):
    """
    Finds the dominant color in an image region (ROI) using K-Means
    and classifies it into a simple color name.
    """
    try:
        # Reshape the ROI into a list of BGR pixels
        pixels = roi.reshape((-1, 3)).astype(np.float32)

        # Define criteria and apply K-Means to find the single dominant color (K=1)
        criteria = (cv2.TERM_CRITERIA_EPS +
                    cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, (center) = cv2.kmeans(pixels, 1, None,
                                    criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

        # 'center' is the dominant BGR color
        dominant_bgr = center[0]

        # Convert the dominant BGR to a 1x1 pixel image, then to HSV
        bgr_pixel = np.uint8([[dominant_bgr.astype(int)]])
        hsv_pixel = cv2.cvtColor(bgr_pixel, cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv_pixel[0], hsv_pixel[1], hsv_pixel[2]

        # Define color name based on HSV thresholds
        if v < 50:
            return "Black"
        if s < 50 and v > 180:
            return "White"
        if s < 50:
            return "Gray"

        # Hue ranges (OpenCV Hue is 0-179)
        if (h < 10) or (h > 165):
            return "Red"
        if h < 25:
            return "Orange"
        if h < 35:
            return "Yellow"
        if h < 85:
            return "Green"
        if h < 130:
            return "Blue"
        if h < 145:
            return "Purple"
        else:  # 145 - 165
            return "Pink"

    except Exception as e:
        # Handle cases where ROI might be empty or K-Means fails
        # print(f"Color detection error: {e}")
        return "Unknown"

def write_structured_data_to_csv(filepath, data, header):
    """
    Writes a list of dictionaries to a CSV file.

    Args:
        filepath (str): The full path for the output CSV file.
        data (list): A list of dictionaries. Each dictionary represents a row.
        header (list): A list of strings for the CSV header (column titles).
                       The order in this list determines the column order.
    """
    # The 'w' mode means we are writing to the file. If the file already exists,
    # its contents will be overwritten.
    # 'newline=""' is a crucial argument when working with the csv module.
    # It prevents extra blank rows from being written into the file.
    try:
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            # DictWriter is used because our data is a list of dictionaries.
            # It maps the dictionary keys to the header fields provided.
            # This is a very convenient way to write structured data.
            writer = csv.DictWriter(csvfile, fieldnames=header)

            # 1. Write the header row to the CSV file.
            writer.writeheader()

            # 2. Write all the data rows to the CSV file.
            #    'writerows' takes an iterable (like our list of dictionaries)
            #    and writes each item as a row.
            writer.writerows(data)

        print(f"Successfully wrote data to '{filepath}'")

    except IOError as e:
        print(f"Error writing to file {filepath}: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")