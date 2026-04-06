# ASEv Multimodal Medical AI Assistant

ASEv is a Streamlit-based multimodal assistant for educational medical screening workflows.

## Modules

1. Medical Image Diagnosis (MRI/X-ray via CLIP + ASEV prototype memory learning)
2. Blood & Urine Test Analysis (rule-based range evaluation + upload parser for TXT/CSV/PDF/Image OCR)
3. Voice Symptom Detection (speech-to-text + symptom-disease matching)

## Core capability

- ASEv continuous learning: users can add new conditions with description, severity, and treatment.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Test

```bash
pytest -q tests -p no:cacheprovider
```

## Main files

- `app.py`: multimodal UI and workflow router
- `medical_recognition.py`: image prediction logic
- `lab_report_analysis.py`: lab rule engine
- `voice_symptom_analysis.py`: speech/symptom pipeline
- `asev_memory.py`: learning memory API

## Safety note

This is an educational prototype and is not a substitute for professional medical diagnosis.


Note: Image-based lab report extraction requires Tesseract OCR installed on your system.


ASEV image learning: in Module 1, use 'ASEV Image Training' to upload labeled disease images and incrementally improve recognition for that condition.

## Imaging Training Pipeline

Dataset layout (recommended):

- `dataset/<modality>/<condition>/<image files>`

Example:

- `dataset/xray/pneumonia/*.png`
- `dataset/mri/brain_tumor/*.jpg`

Train:

```bash
python train.py --data-dir dataset --output-dir models/imaging --epochs 20 --batch-size 16
```

Evaluate:

```bash
python evaluate.py --data-dir dataset --checkpoint models/imaging/best_model.pt
```

Inference integration:

- If `models/imaging/best_model.pt` exists, Module 1 uses it automatically.
- If not available or low confidence, the system falls back to CLIP + ASEV prototype memory.

## Symptom Model

Train symptom-to-disease model from CSV:

`ash
python train_symptom_model.py --csv Symptom2Disease.csv
` 

Voice and typed symptom analysis will automatically use this trained model when available.

