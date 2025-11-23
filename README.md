# Bottle Detection Project (AI Applications)

De `README.md` in deze repository bevat de meest recente informatie over ons werk.  
U vindt hier:

---

## Context of our project
Dit project is gericht op het automatisch detecteren en classificeren van gasflessen met behulp van AI.  
Het doel is flessen te identificeren die niet opnieuw mogen worden gevuld, bijvoorbeeld flessen met deuken of een verkeerde fabrikant.  
Het systeem gebruikt video- of afbeeldingsinvoer en geeft als uitvoer:
- `1` → Hou de fles (OK / **FILL**)
- `0` → Stoot de fles uit (**NOK** / **PUSH**)

---

## Customer requirements
De belangrijkste functionele vereisten zijn:
- Detecteer flessen
- Identificeer zichtbare schade of deuken
- Identificeer of de fles van Primagaz BE of Benegas is
- Controleer of de datum correct is (<x jaar)
- Controleer of het tarra-gewicht in orde is (OCR)
- Bepaal de finale beslissing of de fles “OK” of “NOK” is (De **Super Classifier** logica).

--- 

## General architecture of our algorithm
1. **Image/Video Capture** – Meerdere camera's registreren flessen die op een transportband bewegen.
2. **Object Detection (YOLOv8n)** – Het AI-model detecteert en volgt de fles.
3. **Classification (YOLOv8n-cls)** – De uitgesneden fles (Region of Interest of ROI) wordt geclassificeerd als `OK` of `NOK`.
4. **OCR (Optical Character Recognition)** – Leest het Tarra-gewicht en de datum.
5. **Decision Logic (Sync Video)** – Combineert detectie, classificatie en OCR-resultaten voor de binaire beslissing (`FILL` of `PUSH`).
6. **Output** – Finale metrieken (F2, Dangerous Fills, Tarra Stdev) worden berekend met behulp van het uitvoerlogboek.

Het model is gebaseerd op YOLOv8n, gefinetuned met onze eigen gelabelde dataset van gasflessen.

---

## Latest performance results
*(Resultaten van de `bottle_clf_yolo_general` run op de validatieset)*

### 1. Object Detection (YOLOv8n)
Na initiële finetuning van het **YOLOv8n** detectiemodel:

| Metriek                | Resultaat | Toelichting                                                                                                              |
| :--------------------- | :-------- | :----------------------------------------------------------------------------------------------------------------------- |
| **Accuracy (Overall)** | 99%       | De nauwkeurigheid van het detecteren van de fles.                                                                        |
| **mAP50**              | ~0.97     | De waarde van 0.97 toont aan dat het model nauwkeurig en consistent detecteert, met goed gepositioneerde bounding boxes. |

### 2. Classification (YOLOv8n-cls - OK/NOK)
Dit model is getraind en geëvalueerd op **248 beelden** (43 NOK / 205 OK).

| Metriek                | Resultaat   | Toelichting                                                                                                                                                                                                                                                                                                                                                                 |
| :--------------------- | :---------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Accuracy (Overall)** | **83.47%**  | Algemene nauwkeurigheid op de validatieset.                                                                                                                                                                                                                                                                                                                                 |
| **Recall (NOK)**       | **100.00%** | **Cruciale veiligheidsmetriek:** Alle 43 NOK-flessen werden correct geïdentificeerd (True Positives: 43 / False Negatives: 0). Er zijn geen gevaarlijke flessen gemist.                                                                                                                                                                                                     |
| **Precision (NOK)**    | **51.19%**  | **Efficiëntieprobleem:** Slechts 51.19% van de als NOK gevlagde flessen waren ook echt NOK (41 False Positives). Dit wordt veroorzaakt door een sterke **databiase** waarbij het model bijna alle **groene flessen** als NOK classificeert. Dit wijst op een onevenwicht in de verdeling van de kleuren in de trainingsdata (groene OK-flessen zijn ondervertegenwoordigd). We hebben geprobeerd om meerdere groene OK's toe te voegen maar de groene flessen blijven als nok ge classified worden |
| **F1 Score (NOK)**     | **67.72%**  | De gebalanceerde score voor de NOK klasse.                                                                                                                                                                                                                                                                                                                                  |



### 3. Final Pipeline Metrics (Scripts/tools/sync_video.py)
Dit zijn de end-to-end resultaten van de complete pijplijn (Detectie + Tracking + Classificatie + OCR) op de testvideo's. Deze cijfers meten de finale beslissing van het systeem (`FILL` of `PUSH`).

| Metriek                         | Resultaat (Plaatsaanduiding) | Toelichting                                                                                                               |
| :------------------------------ | :--------------------------- | :------------------------------------------------------------------------------------------------------------------------ |
| **F2 Score**                    | **                     | De primaire score, die **Recall zwaarder weegt** dan Precision.                                                           |
| **Dangerous Fills (FN)**      | **                     | Aantal flessen dat in werkelijkheid NOK was, maar als OK werd doorgelaten door de Super Classifier (veiligheidskritisch). |
| **Tarra Weight Spread (Stdev)** | **                     |                            |

---

## Scripts and tools

| Script                                             | Locatie          | Doel                                                                                                                             |
| :------------------------------------------------- | :--------------- | :------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/train/train.py`                           | `scripts/train/` | Traint het **YOLOv8n Detectiemodel**.                                                                                            |
| `scripts/train/train_classifier.py`                | `scripts/train/` | Traint het **YOLOv8n Classificatiemodel** (General en Detailed).                                                                 |
| `scripts/train/test_model.py`                      | `scripts/train/` | Voert snelle detectie of classificatie **inference** uit op een video of afbeelding.                                             |
| `scripts/tools/extract_rois_for_classification.py` | `scripts/tools/` | **CRUCIAAL** Voorbereidingsstap: snijdt flessen uit (ROIs) op basis van detectie-labels om de classificatie datasets te creëren. |
| `scripts/tools/save_fp_fn_and_detailed_metrics.py` | `scripts/tools/` | Evalueert de classifier op de validatieset, berekent metrics, en slaat de fouten (**FP/FN**) op voor visuele analyse.            |
| `scripts/tools/sync_video.py`                      | `scripts/tools/` | De **Complete Pipeline** voor de finale beslissing per fles (Detectie, Tracking, Classificatie, OCR).                            |
| `scripts/tools/ocr_machine.py`                     | `scripts/tools/` | Logica voor Tarra en Jaar OCR.                                                                                                   |
| `scripts/tools/augmentation.py`                    | `scripts/tools/` | Scripts om de dataset te vergroten door middel van augmentatie.                                                                  |

### Required tools and libraries
- Python 3.8+
- LabelImg (for manual labeling)
- pip install -r requirements.txt
  
---

## How to run 

### 2. Training
* **Detectiemodel trainen:** `python scripts/train/train.py`
* **Classificatiemodel trainen:** `python scripts/train/train_classifier.py` (Kies voor General of Detailed)

### 3. Evaluatie & Testen
* **Nauwkeurige Metriek Evaluatie :** `python scripts/tools/save_fp_fn_and_detailed_metrics.py` 
* **Snelle Visuele Test:** `python scripts/train/test_model.py` (Voer het script uit vanuit de project root)
* **Sync.py** `python scripts/tools/sync_video.py` (Voer het script uit vanuit de project root)



---

## Data

De dataset is niet opgeslagen in GitHub vanwege de omvang. Alle trainings- en validatiebeelden/video's moeten handmatig worden toegevoegd in een lokale `dataset/` of `videos/` folder.

### Huidige Dataset Omvang

| Dataset                              |                             | Train                              | Validation                       | Totaal                                                 |
| :----------------------------------- | :------------------------------- | :--------------------------------- | :------------------------------- | :----------------------------------------------------- |
| **Detectie**                         |  | **214 images**                     | **65 images**                    | 279 images                                             |
| **Classificatie (General - OK/NOK)** |     | **1310 images** (790 OK / 520 NOK) | **248 images** (205 OK / 43 NOK) | 1558 images                                            |
| **Classificatie (Detailed)**         |      | *Nog te labelen*                   | *Nog te labelen*                 | Voor analyse van `damaged`, `dirty`, `old_model`, etc. |