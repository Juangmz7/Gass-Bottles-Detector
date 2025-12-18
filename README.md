# Bottle Detection Project  
AI Applications – Plaguetank

##  Overview
This repository contains the latest documentation and results for the **Bottle Detection Project**, an AI driven computer vision system for inspecting gas bottles on a conveyor belt.

The README provides:
- Project context
- Customer requirements
- System architecture
- Performance metrics
- Available scripts and execution instructions
- Dataset overview

---

##  Project Context
This project implements a **robust computer vision pipeline** for the automatic **detection, classification, and inspection of gas bottles**.

The system makes a **binary decision** for each cylinder:
- **Fill (Ok)**
- **Push (Reject)**

This decision is based on two critical data sources:

### 1. Physical State
- Detection of visible damage or dents
- Brand verification (Primagaz / Benegas)
- General visual classification (OK / NOK)

### 2. Quantitative Data
- Tare weight verification
- Production year verification

The **final output** combines both checks into a single decision per bottle.

---

##  Customer Requirements
The system must be able to:

- Detect gas bottles on a conveyor belt
- Identify visible damage or dents
- Identify whether the bottle is from **Primagaz BE** or **Benegas**
- Verify the production date
- Verify the tare weight
- Output a final decision: **Fill** or **Push**

---

##  System Architecture
The solution follows a **modular and stable pipeline**, optimized for data quality and execution reliability using a **“Best Shot” OCR strategy**.

### Pipeline Steps
1. **Image / Video Capture**  
   Multiple cameras capture bottles moving on a conveyor belt.

2. **Object Detection – YOLOv8n**  
   Bottles are detected and tracked across frames.

3. **Classification – YOLOv8n-cls**  
   The detected bottle ROI is classified as **OK** or **NOK** based on visual defects.

4. **Tracking & Best Shot Selection**  
   - Classification votes are aggregated over time  
   - The highest-quality ROI (“Best Shot”) is saved per bottle

5. **OCR Processing**  
   OCR is executed **only once**, when the bottle leaves the frame:
   - Tare weight
   - Production year

6. **Final Logging**  
   A single CSV entry is written per unique bottle ID, containing:
   - Final status
   - Read tare weight
   - Production year

---

##  Latest Performance Results
Performance measured on a dataset of **85 bottles**, combining detection, classification, and OCR.

### Overall Metrics

| Metric                                  | Value  | 
| --------------------------------------- | ------ | 
| Classification Accuracy                 | 0.6   | 
| MAE (Mean Absolute Error in KG)         | 1.9   | 
| Critical Reading Failures (>500g error) | 17     | 
| Dangerous Fills (>500g error & passed)  | 6      | 
| Safety Critical Misses (Label)          | 9      |
| StDev of Error (KG)                     | 3.6    | 
| Macro Precision                         | 0.65   |
| Macro Recall                            | 0.64   |
| Macro F1-Score                          | 0.63   |

### Training Metrics

| Model                        | Metric         | Best Value |
| ---------------------------- | -------------- | ---------- | 
| YOLOv8n (Detection)          | mAP50–95 (B)   | 0.8947     | 
| YOLOv8n-cls (Classification) | Top-1 Accuracy | 0.9960     | 

---

##  Scripts & How to Run

### 1. Install Tesseract OCR
- Download and install **Tesseract for Windows**
- Note the installation path  
  (e.g. `C:\Program Files\Tesseract-OCR\tesseract.exe`)

#### Install Python Dependencies

pip install -r requirements.txt

### 2. Preparing Models and Data (CRITICAL STEP)
The reported results are generated using specific trained models. These model binaries (.pt files) must be acquired and placed correctly.

#### A. How to Obtain Model Binaries
The trained models are binary files and are not committed directly to the Git repository. The models are distributed via a GitHub Release:
1. Locate the Release: Go to the repository's GitHub page and click on the Releases tab.
2. Download Models: Download the best.pt files attached to the latest release.
3. Place Models: Place the downloaded model binaries into the following required directories:

| Model                        | Folder  |
| ---------------------------- | -------------- |
| Detection Model |	runs/detect/train2/weights/ |
| Classification Model |	runs/classify/train2/weights/ |

#### B. Dataset and Input Data Structure
The training images are available on GitHub.

| Datase type | Purpose    | Required Local Folder                        |
| -------------------- | ----------------------------- | -------- |
| Detection images      | Training data for bounding boxes.   | /dataset/images |
| Classification images | Training data for OK/NOK classification. | /dataset/dataset_classification |
| Input video | Place test video (e.g., cam1.mp4) here to run final_process.py. | /output_video |

### 3. Execution

#### Configure Tesseract Path
The Tesseract path must be configured in Python. Adjust the path in final_process.py:

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

#### Main Execution Scripts

| script                                  | purpose | Execution Command |
| --------------------------------------- | ------- | ----------------- |
| final_process.py | Recommended single-camera pipeline with detection, classification and Best Shot OCR | python scripts/tools/final_process.py |
| sync_video.py | Legacy multi-camera pipeline (3 cameras) | python scripts/tools/classes/main.py |
| train.py | YOLOv8 object detection training | python scripts/train/train.py |
| train_classifier.py | YOLOv8 classification training | python scripts/train/train_classifier.py |


#### Utility & Analysis Scripts

| script              | purpose                                                                             | 
| ------------------- | ----------------------------------------------------------------------------------- | 
| label_nok_interactive.py   | Interactive labeling tool for NOK bottles |
| save_fp_fn_and_detailed_metrics.py     | Detailed performance analysis (FP / FN extraction)                                           
| extract_frames.py         | Frame extraction from video   
| extract_rois_for_classification.py         | Automatic ROI cropping using detection model    


## Data
### Current Dataset Size
| Dataset | Train | Validation | Total |
| ------- | ----- | ---------- | ----- |
| Detection | 214 images | 65 images | 279 |
| Classification | 1310 images (790 OK / 520 NOK) | 248 images (205 OK / 43 NOK) | 1558 |



