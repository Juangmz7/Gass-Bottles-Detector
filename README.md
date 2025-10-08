# Python Virtuele Omgeving Setup

## 1️ Virtuele omgeving maken

### Mac / Linux
```bash
#Make virtual env en start the env
python3 -m venv .venv
source .venv/bin/activate

python -m venv .venv
.venv\Scripts\Activate.ps1

#install packages uit requirements
pip install -r requirements.txt

#Nieuwe package toevoegen
pip install (package-naam)

#Nieuwe packages aan requirements file toevoegen
pip freeze > requirements.txt

#Fine-tune yolo model (het beste model staat dan in: runs/detect/train3/weights/best.pt)
python scripts/train.py

#Test het model met images (resultaten worden opgeslagen in: runs/detect/predict)
python scripts/test_model_images.py

#Test het model met video (resultaten worden ipgeslagen in: runs/detect/predict2)
python scripts/test_model_video.py

#Test het model met val images
python scripts/test_model_images.py

#Voor het testen van het model met een video, moet je de video nog van minio halen. Deze video's zijn 7 minuten lang ofzo, dus ik gebruik het cutvideo script daarvoor.