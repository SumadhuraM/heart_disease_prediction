<div align="center">

#  HeartCare
### Heart Disease Prediction Platform

A professional clinical assessment interface for structured heart disease prediction, built with Streamlit and a trained Random Forest classifier.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-Academic-lightgrey?style=flat-square)

</div>

---

## Overview

HeartCare is a structured clinical assessment platform that enables healthcare professionals to enter patient parameters, generate a heart disease prediction, and download a formatted PDF report. The application is built around a trained Random Forest classifier and a clean, modern Streamlit interface.

The prediction model was trained on the UCI Heart Disease dataset (303 records, 13 clinical features) using a stratified 80/20 train-test split.

> **Important:** HeartCare is not a certified medical device. It has not been clinically validated and must not be used for diagnosis, triage, or treatment decisions. It is intended for academic and research demonstration purposes only.

---

## Features

| Feature | Description |
|---|---|
| **Structured Assessment Form** | 13-parameter patient assessment form organised into logical clinical sections |
| **Heart Disease Prediction** | Automated prediction with an associated probability score using a trained Random Forest model |
| **Case Review** | Displays the prediction result and all 13 submitted patient parameters in a clean layout |
| **PDF Report** | Downloadable, professionally formatted assessment report containing the prediction result and patient parameters |
| **Auto Case Reference** | Assessments are automatically assigned a reference — CASE-001, CASE-002, and so on |

---

## Assessment Workflow

```
Dashboard  →  New Assessment  →  Generate Prediction  →  Case Review  →  Download PDF
```

1. The application launches directly on the **Dashboard**
2. Click **Start New Assessment** to open the assessment form
3. Enter the patient's 13 clinical parameters accurately
4. Tick the confirmation checkbox and click **Generate Prediction**
5. The app navigates automatically to **Case Review**
6. Review the prediction result and submitted parameters
7. Download the **PDF report** for documentation

---

## Project Structure

```
Heart-Disease-Prediction-main/
│
├── heartcare_clinician_review_app.py   ← Main HeartCare application
│
├── models/
│   ├── random_forest.joblib            ← Trained Random Forest classifier (used by HeartCare)
│   ├── feature_columns.joblib          ← Feature column order for prediction input
│   ├── logistic_regression.joblib      ← Logistic Regression model
│   ├── ann.keras                       ← Artificial Neural Network model
│   ├── cnn_1d.keras                    ← 1D Convolutional Neural Network model
│   ├── dl_scaler.joblib                ← Scaler for deep learning models
│   ├── dl_imputer.joblib               ← Imputer for deep learning models
│   └── evaluation_metrics.json        ← Hold-out evaluation metrics for all four models
│
├── train_models.py                     ← Trains and saves all four models
├── heart.csv                           ← UCI Heart Disease dataset (303 rows, 13 features)
├── requirements.txt                    ← Python dependencies
├── Heart_disease_prediction.ipynb      ← Original reference notebook
└── app.py                              ← Alternative multi-model Streamlit app
```

---

## Models

The project trains four models using `train_models.py`:

| Model | Type | Used by HeartCare |
|---|---|---|
| Random Forest | Machine Learning | ✅ Yes |
| Logistic Regression | Machine Learning | — |
| Artificial Neural Network (ANN) | Deep Learning | — |
| 1D Convolutional Neural Network | Deep Learning (experimental) | — |

HeartCare uses the **Random Forest** model exclusively. The other models are trained and evaluated for academic comparison.

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI Heart Disease Dataset |
| File | `heart.csv` |
| Records | 303 |
| Input Features | 13 |
| Target | Binary — `0` (no disease), `1` (disease present) |
| Train/Test Split | Stratified 80/20, `random_state=42` |

**Features:** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

---

## Setup

### Requirements

- Python 3.10 or 3.11
- A virtual environment is strongly recommended

### Installation

```bash
# 1. Create and activate a virtual environment
py -3.11 -m venv venv
venv\Scripts\Activate.ps1        # Windows PowerShell
# source venv/bin/activate        # macOS / Linux

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install reportlab
```

### Train the Models

Run once from the project folder to generate all model artifacts in `models/`:

```bash
python train_models.py
```

---

## Running the Application

```bash
streamlit run heartcare_clinician_review_app.py
```

The application opens at `http://localhost:8501` and launches directly on the Dashboard.

---

## Verified Test Inputs

Use these to confirm the application and model are working correctly end-to-end.

### Sample 1 — Expected Result: 🔴 Positive Indicator

| Parameter | Value |
|---|---|
| Age | 52 |
| Biological Sex | Male |
| Chest Pain Type | Non-Anginal Pain |
| Resting Blood Pressure | 138 mm Hg |
| Serum Cholesterol | 223 mg/dL |
| Fasting Blood Sugar > 120 mg/dL | No |
| Resting ECG | ST-T Wave Abnormality |
| Max Heart Rate Achieved | 169 |
| Exercise-Induced Angina | No |
| ST Depression (Oldpeak) | 0.0 |
| Peak Exercise ST Segment Slope | Downsloping |
| Number of Major Vessels | 4 |
| Thalassemia Result | Fixed Defect |

### Sample 2 — Expected Result: 🟢 No Positive Indicator

| Parameter | Value |
|---|---|
| Age | 67 |
| Biological Sex | Male |
| Chest Pain Type | Asymptomatic |
| Resting Blood Pressure | 160 mm Hg |
| Serum Cholesterol | 286 mg/dL |
| Fasting Blood Sugar > 120 mg/dL | No |
| Resting ECG | Left Ventricular Hypertrophy |
| Max Heart Rate Achieved | 108 |
| Exercise-Induced Angina | Yes |
| ST Depression (Oldpeak) | 1.5 |
| Peak Exercise ST Segment Slope | Flat |
| Number of Major Vessels | 3 |
| Thalassemia Result | Normal |

---

## Disclaimer

HeartCare is an academic and research demonstration application. It is not a certified medical device, has not been validated in a clinical setting, and must not be used to diagnose, triage, or inform treatment decisions for real patients. Use synthetic or appropriately de-identified data for all demonstrations and testing.

---

<div align="center">
<b> HeartCare</b> · Heart Disease Prediction Platform · Academic / Research Use Only
</div>
