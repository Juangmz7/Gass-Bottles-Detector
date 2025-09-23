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
