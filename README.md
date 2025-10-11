# Bottle Detection Project (AI Applications)

The `README.md` in this repository holds the latest information about our work.  
You can find here:

---

## Context of our project
This project aims to automatically detect and classify gas bottles using AI and computer vision.  
The goal is to identify bottles that should not be refilled, for example bottles that have a dent in them or where the manufacturer is not correct.  
The system uses video or image input and outputs either:
- `1` → keep the bottle  
- `0` → push the bottle out  

---

## Customer requirements
The main functional requirements are:
- Detect bottles
- Identify visible damage or dents
- Identify if the bottle is from Primagaz BE or Benegas 
- Check if the date is correct, <x 
- Check the if the tarra weight is ok
- Decide if the bottle is “OK” or “NOK”

---

## General architecture of our algorithm
1. Image/Video Capture – a single or multiple cameras record bottles moving on a conveyor.
2. Object Detection (YOLOv8) – the AI model detects and classifies bottles (front/side/back views).
3. Decision Logic – combines detections and classification results to produce a binary decision (`OK` or `NOK`).
4. Output – visual feedback (bounding boxes with confidence scores) or automated signal to a pusher mechanism.

The model is based on YOLOv8n, fine-tuned with our own labeled dataset of gas bottles.

---

## Latest performance results
After initial fine-tuning with approximately:
- 200 training images
- 20 validation images
the model achieved:

Metric     Value 
---------  ----- 
Precision  ~0.95 
Recall     ~1.00 
mAP50      ~0.97

---

## Scripts and tools

Script                   | Purpose                                      |
------------------------ | -------------------------------------------- |
scripts/train_model.py   | Trains the YOLOv8n model using `dataset.yaml` |
scripts/test_model.py    | Runs detection on images or video clips      |
scripts/video_cut.py     | Cuts long videos into short 20s test clips   |

### Required tools and libraries
- Python 3.8+
- LabelImg (for manual labeling)
- pip install -r requirements.txt
  
---

## How to run
Train your model:
python scripts/train_model.py

Test your model:
python scripts/test_model.py

---

## Data
The dataset is not stored in GitHub due to size limitations.  
All training and validation images/videos must be added manually in a local `dataset/` or `videos/` folder.  
These folders are listed in `.gitignore`.



