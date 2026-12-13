"""
HeartCare | Clinician Review Application
-----------------------------------------
Professional healthcare UI redesign.
ML pipeline, model loading, feature mappings, and prediction logic are unchanged.

Required files:
    models/random_forest.joblib
    models/feature_columns.joblib
"""

from pathlib import Path
from datetime import datetime
import io
import json

import joblib
import pandas as pd
import streamlit as st

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import SimpleDocTemplate
from reportlab.platypus import Spacer
from reportlab.platypus import Table
from reportlab.platypus import TableStyle
from reportlab.platypus import HRFlowable
from reportlab.platypus import KeepTogether
from reportlab.platypus import Paragraph


# ─────────────────────────────────────────────
# Config and model loading  (UNCHANGED)
# ─────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "random_forest.joblib"
FEATURES_PATH = MODEL_DIR / "feature_columns.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"

st.set_page_config(
    page_title="HeartCare | Heart Disease Prediction Platform",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing HeartCare…")
def load_model_artifacts():
    missing = [p.name for p in (MODEL_PATH, FEATURES_PATH) if not p.exists()]
    if missing:
        return None, None, missing
    estimator = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURES_PATH)
    return estimator, list(feature_names), []


model, feature_columns, missing_files = load_model_artifacts()


# ─────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────

defaults = {
    "page": "Dashboard",
    "current_case": None,
    "case_history": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────
# Global CSS / theme
# ─────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* ── Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    /* ── Animated background ── */
    @keyframes gradShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @media (prefers-reduced-motion: reduce) {
        .stApp { animation: none !important; }
    }

    /* ── Root palette ── */
    :root {
        --primary:   #1a56db;
        --primary-d: #1447bb;
        --teal:      #0d9488;
        --teal-l:    #ccfbf1;
        --navy:      #0f172a;
        --slate:     #334155;
        --muted:     #64748b;
        --subtle:    #94a3b8;
        --line:      #e2e8f0;
        --canvas:    #f8fafc;
        --white:     #ffffff;
        --positive:  #be123c;
        --positive-bg: #fff1f2;
        --positive-border: #fecdd3;
        --negative:  #047857;
        --negative-bg: #ecfdf5;
        --negative-border: #a7f3d0;
        --warn-bg:   #fffbeb;
        --warn-border:#fde68a;
        --warn-text: #92400e;
        --card-shadow: 0 1px 3px rgba(15,23,42,.06), 0 4px 16px rgba(15,23,42,.06);
    }

    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--navy);
    }
    .stApp {
        background: linear-gradient(135deg, #f0f7ff 0%, #f8fafc 40%, #f0fdfa 70%, #f8fafc 100%);
        background-size: 400% 400%;
        animation: gradShift 20s ease infinite;
    }
    .block-container {
        max-width: 1280px;
        padding-top: 1.5rem;
        padding-bottom: 4rem;
    }
    h1,h2,h3,h4,h5 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--navy);
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--white) !important;
        border-right: 1px solid var(--line);
        box-shadow: 2px 0 12px rgba(15,23,42,.04);
    }
    [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

    /* ── Sidebar nav buttons ── */
    .nav-btn {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 14px;
        border-radius: 10px;
        margin: 2px 0;
        cursor: pointer;
        font-size: 14px;
        font-weight: 500;
        color: var(--slate);
        transition: background .15s, color .15s;
        border: none;
        width: 100%;
        text-align: left;
        background: transparent;
    }
    .nav-btn:hover  { background: #eff6ff; color: var(--primary); }
    .nav-btn.active { background: #eff6ff; color: var(--primary); font-weight: 600; }
    .nav-icon { font-size: 16px; }

    /* ── Brand ── */
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 0 20px;
    }
    .brand-logo {
        width: 42px; height: 42px;
        background: linear-gradient(135deg, var(--primary) 0%, var(--teal) 100%);
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 22px;
        box-shadow: 0 4px 12px rgba(26,86,219,.25);
    }
    .brand-text-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 19px;
        font-weight: 800;
        color: var(--navy);
    }
    .brand-text-sub {
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 1.2px;
        color: var(--subtle);
        text-transform: uppercase;
    }

    /* ── Page header ── */
    .page-header {
        background: linear-gradient(120deg, #1a56db 0%, #0d9488 100%);
        border-radius: 20px;
        padding: 32px 36px;
        margin-bottom: 28px;
        color: white;
        position: relative;
        overflow: hidden;
    }
    .page-header::before {
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: rgba(255,255,255,.07);
        border-radius: 50%;
    }
    .page-header::after {
        content: '';
        position: absolute;
        bottom: -60px; right: 80px;
        width: 160px; height: 160px;
        background: rgba(255,255,255,.05);
        border-radius: 50%;
    }
    .page-header-eyebrow {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        opacity: .75;
        margin-bottom: 8px;
    }
    .page-header-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 28px;
        font-weight: 800;
        margin-bottom: 10px;
        line-height: 1.25;
    }
    .page-header-desc {
        font-size: 14px;
        line-height: 1.65;
        opacity: .85;
        max-width: 760px;
    }

    /* ── Cards ── */
    .card {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: var(--card-shadow);
        height: 100%;
        transition: box-shadow .2s, transform .2s;
    }
    .card:hover { box-shadow: 0 4px 24px rgba(15,23,42,.1); transform: translateY(-1px); }
    .card-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: var(--subtle);
        margin-bottom: 8px;
    }
    .card-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 26px;
        font-weight: 800;
        color: var(--navy);
    }
    .card-note {
        font-size: 12px;
        color: var(--muted);
        margin-top: 6px;
        line-height: 1.5;
    }

    /* ── Feature cards on dashboard ── */
    .feature-card {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 24px;
        height: 100%;
        box-shadow: var(--card-shadow);
        transition: box-shadow .2s, transform .2s;
    }
    .feature-card:hover { box-shadow: 0 6px 28px rgba(15,23,42,.1); transform: translateY(-2px); }
    .feature-icon {
        width: 44px; height: 44px;
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        font-size: 20px;
        margin-bottom: 14px;
    }
    .feature-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 15px;
        font-weight: 700;
        color: var(--navy);
        margin-bottom: 8px;
    }
    .feature-desc {
        font-size: 13px;
        color: var(--muted);
        line-height: 1.6;
    }

    /* ── Section headings ── */
    .section-head {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 28px 0 16px;
    }
    .section-icon {
        width: 32px; height: 32px;
        background: linear-gradient(135deg, #eff6ff, #f0fdfa);
        border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 15px;
    }
    .section-title-text {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 16px;
        font-weight: 700;
        color: var(--navy);
    }
    .section-sub-text {
        font-size: 12px;
        color: var(--muted);
        margin-top: 2px;
    }

    /* ── Form section wrapper ── */
    .form-section {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 24px 26px;
        margin-bottom: 20px;
        box-shadow: var(--card-shadow);
    }
    .form-section-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 14px;
        font-weight: 700;
        color: var(--primary);
        letter-spacing: .2px;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 7px;
    }
    .form-section-sub {
        font-size: 12px;
        color: var(--muted);
        margin-bottom: 18px;
    }

    /* ── Result blocks ── */
    .result-positive {
        background: var(--positive-bg);
        border: 1.5px solid var(--positive-border);
        border-radius: 16px;
        padding: 24px 26px;
        margin-bottom: 16px;
    }
    .result-negative {
        background: var(--negative-bg);
        border: 1.5px solid var(--negative-border);
        border-radius: 16px;
        padding: 24px 26px;
        margin-bottom: 16px;
    }
    .result-eyebrow {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.3px;
        text-transform: uppercase;
        opacity: .7;
        margin-bottom: 8px;
    }
    .result-positive .result-eyebrow { color: var(--positive); }
    .result-negative .result-eyebrow { color: var(--negative); }
    .result-heading {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 22px;
        font-weight: 800;
        margin-bottom: 8px;
    }
    .result-positive .result-heading { color: var(--positive); }
    .result-negative .result-heading { color: var(--negative); }
    .result-body { font-size: 13px; line-height: 1.6; color: var(--slate); }

    /* ── Notice / info banners ── */
    .notice-warn {
        background: var(--warn-bg);
        border: 1px solid var(--warn-border);
        border-radius: 12px;
        padding: 13px 16px;
        font-size: 12.5px;
        color: var(--warn-text);
        line-height: 1.6;
        margin: 12px 0 20px;
    }
    .notice-info {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 12px;
        padding: 13px 16px;
        font-size: 12.5px;
        color: #1e40af;
        line-height: 1.6;
        margin: 12px 0 20px;
    }

    /* ── Probability badge ── */
    .prob-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        margin-top: 10px;
    }
    .prob-badge-high { background: #fff1f2; color: var(--positive); border: 1px solid var(--positive-border); }
    .prob-badge-low  { background: var(--negative-bg); color: var(--negative); border: 1px solid var(--negative-border); }

    /* ── Detail table ── */
    .detail-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 10px;
        margin-top: 4px;
    }
    .detail-item {
        background: #f8fafc;
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 10px 14px;
    }
    .detail-item-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: .8px;
        text-transform: uppercase;
        color: var(--subtle);
        margin-bottom: 3px;
    }
    .detail-item-value {
        font-size: 14px;
        font-weight: 600;
        color: var(--navy);
    }

    /* ── Buttons ── */
    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(135deg, var(--primary) 0%, #2563eb 100%);
        color: #fff;
        border: 0;
        border-radius: 11px;
        min-height: 44px;
        font-weight: 600;
        font-size: 14px;
        letter-spacing: .2px;
        box-shadow: 0 2px 8px rgba(26,86,219,.3);
        transition: all .2s;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, var(--primary-d) 0%, #1d4ed8 100%);
        box-shadow: 0 4px 16px rgba(26,86,219,.4);
        transform: translateY(-1px);
    }

    /* ── Inputs ── */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 10px !important;
        border-color: var(--line) !important;
        background: #fbfcff !important;
    }
    div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="input"] > div:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 3px rgba(26,86,219,.12) !important;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: var(--white);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: var(--card-shadow);
    }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--line);
    }

    /* ── Footer ── */
    .app-footer {
        text-align: center;
        color: var(--subtle);
        font-size: 12px;
        font-weight: 500;
        padding-top: 24px;
        margin-top: 40px;
        border-top: 1px solid var(--line);
        line-height: 1.8;
    }
    .app-footer-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 15px;
        font-weight: 700;
        color: var(--navy);
        display: block;
        margin-bottom: 2px;
    }
    .app-footer-sub {
        font-size: 11px;
        color: var(--subtle);
    }

    /* ── Workflow steps ── */
    .workflow-steps {
        display: flex;
        gap: 0;
        margin: 16px 0;
    }
    .wf-step {
        flex: 1;
        text-align: center;
        position: relative;
    }
    .wf-step:not(:last-child)::after {
        content: '→';
        position: absolute;
        right: -8px;
        top: 14px;
        color: var(--subtle);
        font-size: 16px;
    }
    .wf-num {
        width: 32px; height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, var(--primary), var(--teal));
        color: white;
        font-weight: 700;
        font-size: 13px;
        display: flex; align-items: center; justify-content: center;
        margin: 0 auto 7px;
    }
    .wf-label { font-size: 12px; font-weight: 600; color: var(--slate); }

    /* ── Suggestion cards ── */
    .suggestion-card {
        background: #f8fafc;
        border-left: 3px solid var(--primary);
        border-radius: 0 10px 10px 0;
        padding: 12px 16px;
        margin-bottom: 10px;
        font-size: 13px;
        color: var(--slate);
        line-height: 1.6;
    }
    .suggestion-card b { color: var(--navy); }

    /* ── Hide default Streamlit UI clutter ── */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# ML helper functions  (UNCHANGED logic)
# ─────────────────────────────────────────────

def make_input_row(values: dict) -> pd.DataFrame:
    return pd.DataFrame([values]).reindex(columns=feature_columns)


def get_positive_probability(estimator, frame):
    if not hasattr(estimator, "predict_proba"):
        return None
    probabilities = estimator.predict_proba(frame)[0]
    classes = list(estimator.classes_)
    if 1 not in classes:
        return None
    return float(probabilities[classes.index(1)])


# ─────────────────────────────────────────────
# UI helper: readable labels for inputs
# ─────────────────────────────────────────────

FIELD_LABELS = {
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar > 120 mg/dL",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate Achieved",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels (Fluoroscopy)",
    "thal": "Thalassemia",
}

SEX_MAP       = {0: "Female", 1: "Male"}
CP_MAP        = {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal Pain", 3: "Asymptomatic"}
FBS_MAP       = {0: "No", 1: "Yes"}
RESTECG_MAP   = {0: "Normal", 1: "ST-T Wave Abnormality", 2: "LV Hypertrophy"}
EXANG_MAP     = {0: "No", 1: "Yes"}
SLOPE_MAP     = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}
THAL_MAP      = {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}

def humanise_inputs(raw: dict) -> dict:
    return {
        "Age": f"{raw['age']} years",
        "Sex": SEX_MAP.get(raw["sex"], raw["sex"]),
        "Chest Pain Type": CP_MAP.get(raw["cp"], raw["cp"]),
        "Resting BP": f"{raw['trestbps']} mm Hg",
        "Cholesterol": f"{raw['chol']} mg/dL",
        "Fasting Blood Sugar >120": FBS_MAP.get(raw["fbs"], raw["fbs"]),
        "Resting ECG": RESTECG_MAP.get(raw["restecg"], raw["restecg"]),
        "Max Heart Rate": str(raw["thalach"]),
        "Exercise-Induced Angina": EXANG_MAP.get(raw["exang"], raw["exang"]),
        "ST Depression": str(raw["oldpeak"]),
        "ST Slope": SLOPE_MAP.get(raw["slope"], raw["slope"]),
        "Major Vessels": str(raw["ca"]),
        "Thalassemia": THAL_MAP.get(raw["thal"], raw["thal"]),
    }


# ─────────────────────────────────────────────
# PDF generation
# ─────────────────────────────────────────────

def build_pdf(case: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.2 * cm,
    )

    styles = getSampleStyleSheet()
    primary = colors.HexColor("#1a56db")
    teal    = colors.HexColor("#0d9488")
    navy    = colors.HexColor("#0f172a")
    slate   = colors.HexColor("#334155")
    muted   = colors.HexColor("#64748b")
    line_c  = colors.HexColor("#e2e8f0")
    pos_c   = colors.HexColor("#be123c")
    neg_c   = colors.HexColor("#047857")

    title_style = ParagraphStyle("title", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=20, textColor=navy,
        spaceAfter=4, leading=26)
    sub_style = ParagraphStyle("sub", parent=styles["Normal"],
        fontName="Helvetica", fontSize=10, textColor=muted, spaceAfter=16)
    section_style = ParagraphStyle("section", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=11, textColor=primary,
        spaceBefore=14, spaceAfter=6)
    body_style = ParagraphStyle("body", parent=styles["Normal"],
        fontName="Helvetica", fontSize=10, textColor=slate,
        leading=16, spaceAfter=4)
    small_style = ParagraphStyle("small", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.5, textColor=muted,
        leading=13, spaceAfter=4)
    result_style = ParagraphStyle("result", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=13, spaceAfter=4)

    flowables = []

    # Header
    flowables.append(Paragraph("  HeartCare", title_style))
    flowables.append(Paragraph("Clinical Assessment Report", sub_style))
    flowables.append(HRFlowable(width="100%", thickness=1, color=line_c))
    flowables.append(Spacer(1, 10))

    # Meta
    meta_data = [
        ["Report Date", datetime.now().strftime("%B %d, %Y  %H:%M")],
        ["Case Reference", case["case_id"]],
        ["Assessment Created", case["created_at"]],
    ]
    meta_table = Table(meta_data, colWidths=[5 * cm, None])
    meta_table.setStyle(TableStyle([
        ("FONTNAME",   (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",   (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",   (0, 0), (-1, -1), 10),
        ("TEXTCOLOR",  (0, 0), (0, -1), muted),
        ("TEXTCOLOR",  (1, 0), (1, -1), navy),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
    ]))
    flowables.append(meta_table)
    flowables.append(Spacer(1, 14))
    flowables.append(HRFlowable(width="100%", thickness=1, color=line_c))

    # Prediction result
    flowables.append(Paragraph("Prediction Result", section_style))
    prediction = case["prediction"]
    prob = case.get("probability")
    if prediction == 1:
        result_text = "Positive Indicator Detected"
        result_color = pos_c
        result_detail = "The submitted patient parameters resulted in a positive heart disease prediction."
    else:
        result_text = "No Positive Indicator Detected"
        result_color = neg_c
        result_detail = "The submitted patient parameters did not result in a positive heart disease prediction."

    result_para = ParagraphStyle("rp", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=13, textColor=result_color)
    flowables.append(Paragraph(result_text, result_para))
    if prob is not None:
        flowables.append(Paragraph(
            f"Confidence score: {prob * 100:.1f}%  (classifier output probability)",
            small_style
        ))
    flowables.append(Spacer(1, 4))
    flowables.append(Paragraph(result_detail, body_style))
    flowables.append(Spacer(1, 10))
    flowables.append(HRFlowable(width="100%", thickness=1, color=line_c))

    # Patient data table
    flowables.append(Paragraph("Assessment Parameters", section_style))
    human = humanise_inputs(case["inputs"])
    rows = [["Parameter", "Value"]] + [[k, v] for k, v in human.items()]
    param_table = Table(rows, colWidths=[8 * cm, None])
    param_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), primary),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID",          (0, 0), (-1, -1), 0.4, line_c),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("TEXTCOLOR",     (0, 1), (0, -1), muted),
        ("TEXTCOLOR",     (1, 1), (1, -1), navy),
    ]))
    flowables.append(param_table)
    flowables.append(Spacer(1, 10))
    flowables.append(HRFlowable(width="100%", thickness=1, color=line_c))

    # Footer
    flowables.append(Spacer(1, 8))
    disclaimer = (
        "This report is generated by HeartCare, an assessment support tool. It is not a clinical diagnosis "
        "and must not be used as the sole basis for patient-care decisions. All findings require independent "
        "clinical evaluation by a qualified healthcare professional. This tool has not been validated as a medical device."
    )
    flowables.append(Paragraph(disclaimer, small_style))

    doc.build(flowables)
    return buf.getvalue()


# ─────────────────────────────────────────────
# Suggestion generator (clinical review points)
# ─────────────────────────────────────────────

def generate_suggestions(case: dict) -> list[str]:
    """
    Returns patient-specific lifestyle and wellness suggestions based on
    the submitted assessment parameters.  These are general health improvement
    pointers — not medical prescriptions or treatment recommendations.
    """
    inp = case["inputs"]
    suggestions = []

    # Blood pressure
    trestbps = inp.get("trestbps", 0)
    if trestbps >= 140:
        suggestions.append(
            f"<b>Manage Blood Pressure ({trestbps} mm Hg):</b> Reducing sodium intake to under 2,300 mg/day, "
            "following a DASH-style diet rich in fruits, vegetables, and low-fat dairy, and practising "
            "stress-reduction techniques such as deep breathing or meditation may help lower resting blood pressure."
        )
    elif trestbps >= 120:
        suggestions.append(
            f"<b>Monitor Blood Pressure ({trestbps} mm Hg):</b> Blood pressure is in the elevated range. "
            "Regular monitoring, limiting caffeine and alcohol, and maintaining a healthy body weight are "
            "practical steps to prevent progression to hypertension."
        )

    # Cholesterol
    chol = inp.get("chol", 0)
    if chol >= 240:
        suggestions.append(
            f"<b>Lower Cholesterol ({chol} mg/dL):</b> Replacing saturated fats with unsaturated fats "
            "(olive oil, nuts, avocado), increasing soluble fibre intake (oats, legumes, fruits), "
            "and engaging in at least 150 minutes of moderate aerobic activity per week can meaningfully "
            "reduce LDL cholesterol levels."
        )
    elif chol >= 200:
        suggestions.append(
            f"<b>Watch Cholesterol ({chol} mg/dL):</b> Borderline cholesterol levels respond well to "
            "dietary adjustments — reducing processed foods and trans fats, and adding plant sterols "
            "through foods like fortified spreads, nuts, and seeds."
        )

    # Fasting blood sugar
    if inp.get("fbs") == 1:
        suggestions.append(
            "<b>Blood Sugar Management:</b> Fasting blood sugar above 120 mg/dL suggests the importance "
            "of monitoring carbohydrate intake, choosing low glycaemic index foods, staying physically active, "
            "and maintaining a healthy weight to support better glucose regulation."
        )

    # Exercise-induced angina
    if inp.get("exang") == 1:
        suggestions.append(
            "<b>Gradual, Supervised Physical Activity:</b> Exercise-induced angina has been noted. "
            "Low-impact activities such as walking, swimming, or cycling — started gently and increased "
            "gradually — can improve cardiovascular fitness. Avoid sudden intense exertion and always "
            "warm up and cool down properly."
        )

    # Max heart rate (low exercise capacity)
    thalach = inp.get("thalach", 0)
    if thalach < 120:
        suggestions.append(
            f"<b>Improve Exercise Capacity (Max HR: {thalach} bpm):</b> A lower maximum heart rate "
            "can reflect reduced cardiovascular fitness. Building stamina through regular, progressive "
            "low-intensity aerobic exercise — such as brisk walking 20–30 minutes daily — can improve "
            "exercise tolerance over time."
        )

    # ST depression
    oldpeak = inp.get("oldpeak", 0)
    if oldpeak >= 2.0:
        suggestions.append(
            f"<b>Stress Reduction (ST Depression: {oldpeak}):</b> Elevated ST depression during exercise "
            "highlights the value of managing physical and emotional stress. Mindfulness, yoga, adequate "
            "sleep (7–9 hours), and avoiding overexertion can support heart health."
        )

    # Chest pain type
    cp = inp.get("cp")
    if cp == 0:
        suggestions.append(
            "<b>Angina Symptom Awareness:</b> Typical angina symptoms are often triggered by physical "
            "exertion or emotional stress. Keeping a symptom diary, avoiding extreme temperatures, "
            "eating smaller and more frequent meals, and managing stress levels can help reduce the "
            "frequency and intensity of episodes."
        )
    elif cp == 3:
        suggestions.append(
            "<b>Asymptomatic Risk Awareness:</b> The absence of typical chest pain symptoms does not "
            "mean cardiac risk is absent. Maintaining a heart-healthy lifestyle — regular exercise, "
            "balanced diet, not smoking, and routine health check-ups — is especially important for "
            "asymptomatic individuals."
        )

    # Age-related
    age = inp.get("age", 0)
    if age >= 60:
        suggestions.append(
            f"<b>Age-Appropriate Heart Care ({age} years):</b> Regular health screenings, staying "
            "physically active with low-impact exercises, maintaining social connections, getting "
            "adequate sleep, and following a Mediterranean-style diet are particularly beneficial "
            "for cardiovascular health in this age group."
        )

    # Thalassemia reversible defect
    if inp.get("thal") == 3:
        suggestions.append(
            "<b>Support Cardiac Circulation:</b> A reversible perfusion pattern suggests potential "
            "benefit from lifestyle changes that improve myocardial blood flow — including smoking "
            "cessation if applicable, regular moderate exercise, maintaining a healthy weight, "
            "and managing stress levels consistently."
        )

    # Number of vessels
    ca = inp.get("ca", 0)
    if ca >= 1:
        suggestions.append(
            f"<b>Heart-Healthy Lifestyle ({ca} vessel{'s' if ca>1 else ''} noted):</b> An anti-inflammatory, "
            "heart-protective diet — high in omega-3 fatty acids (oily fish, flaxseed), colourful "
            "vegetables, whole grains, and low in processed meats and refined sugars — supports "
            "long-term vascular health."
        )

    # Sex-specific
    if inp.get("sex") == 1:
        suggestions.append(
            "<b>General Wellness:</b> Regular moderate exercise, not smoking, limiting alcohol to "
            "recommended guidelines, maintaining a healthy BMI, and scheduling routine cardiovascular "
            "check-ups are core pillars of heart health."
        )
    else:
        suggestions.append(
            "<b>General Wellness:</b> Heart disease risk in women is often underestimated. "
            "Regular physical activity, a balanced diet, stress management, good sleep hygiene, "
            "and routine health screenings are all important protective habits."
        )

    # Fallback if nothing triggered
    if not suggestions:
        suggestions.append(
            "<b>Maintain Heart Health:</b> Continue regular physical activity (at least 150 minutes "
            "of moderate exercise per week), follow a balanced diet low in saturated fat and sodium, "
            "avoid smoking, limit alcohol, manage stress, and attend routine health check-ups."
        )

    return suggestions


# ─────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────

PAGES = [
    ("Dashboard",       "🏠"),
    ("New Assessment",  "📋"),
    ("Case Review",     "🔍"),
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-logo">🫀</div>
            <div>
                <div class="brand-text-name">HeartCare</div>
                <div class="brand-text-sub">Clinical Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**NAVIGATION**", help="")
    for page_name, icon in PAGES:
        is_active = (st.session_state.page == page_name)
        btn_class = "nav-btn active" if is_active else "nav-btn"
        if st.button(
            f"{icon}  {page_name}",
            key=f"nav_{page_name}",
            use_container_width=True,
        ):
            st.session_state.page = page_name
            st.rerun()

    st.markdown("---")

    total_cases = len(st.session_state.case_history)
    pos_cases   = sum(1 for c in st.session_state.case_history if c["prediction"] == 1)
    st.markdown(
        f"""
        <div style="font-size:11px; color:#64748b; line-height:1.9;">
            <b style="color:#0f172a;">Session Summary</b><br>
            Total assessments: <b style="color:#0f172a;">{total_cases}</b><br>
            Positive indicators: <b style="color:#be123c;">{pos_cases}</b><br>
            Negative indicators: <b style="color:#047857;">{total_cases - pos_cases}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<div style="font-size:10px;color:#94a3b8;line-height:1.7;">HeartCare Assessment Platform<br>For professional use only.<br>Not a certified medical device.</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# Model availability guard
# ─────────────────────────────────────────────

if model is None:
    st.error("Required model files are not available. Please ensure the following files exist in your `models/` folder:")
    st.code("models/random_forest.joblib\nmodels/feature_columns.joblib", language="text")
    st.stop()


# ─────────────────────────────────────────────
# PAGE: Dashboard
# ─────────────────────────────────────────────

if st.session_state.page == "Dashboard":

    st.markdown(
        """
        <div class="page-header">
            <div class="page-header-eyebrow">HeartCare – Heart Disease Prediction Platform</div>
            <div class="page-header-title">Clinical Assessment Interface<br>for Healthcare Professionals</div>
            <div class="page-header-desc">
                A structured clinical assessment workspace that helps healthcare professionals
                systematically evaluate cardiac risk indicators, review assessment findings,
                and document patient cases with professional-grade reporting.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Workflow steps
    st.markdown(
        """
        <div style="background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:22px 28px;margin-bottom:24px;box-shadow:0 1px 3px rgba(15,23,42,.06);">
            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:14px;font-weight:700;color:#0f172a;margin-bottom:16px;">
                Assessment Workflow
            </div>
            <div style="display:flex;align-items:center;gap:0;justify-content:space-between;">
                <div style="text-align:center;flex:1;">
                    <div style="width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#1a56db,#0d9488);color:white;font-weight:700;font-size:14px;display:flex;align-items:center;justify-content:cen
