from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")
st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's clinical parameters and select one of the four trained models.")
st.info("Educational demonstration only. This application does not provide a medical diagnosis. Consult a qualified healthcare professional for medical decisions.")

MODEL_OPTIONS = [
    "Logistic Regression",
    "Random Forest",
    "Artificial Neural Network (ANN)",
    "1D Convolutional Neural Network (1D-CNN)",
]

@st.cache_resource
def load_artifacts():
    required = [MODEL_DIR / "logistic_regression.joblib", MODEL_DIR / "random_forest.joblib",
                MODEL_DIR / "ann.keras", MODEL_DIR / "cnn_1d.keras",
                MODEL_DIR / "dl_imputer.joblib", MODEL_DIR / "dl_scaler.joblib",
                MODEL_DIR / "feature_columns.joblib"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return None, missing
    import tensorflow as tf
    models = {
        "Logistic Regression": joblib.load(MODEL_DIR / "logistic_regression.joblib"),
        "Random Forest": joblib.load(MODEL_DIR / "random_forest.joblib"),
        "Artificial Neural Network (ANN)": tf.keras.models.load_model(MODEL_DIR / "ann.keras"),
        "1D Convolutional Neural Network (1D-CNN)": tf.keras.models.load_model(MODEL_DIR / "cnn_1d.keras"),
    }
    extras = {
        "imputer": joblib.load(MODEL_DIR / "dl_imputer.joblib"),
        "scaler": joblib.load(MODEL_DIR / "dl_scaler.joblib"),
        "columns": joblib.load(MODEL_DIR / "feature_columns.joblib"),
    }
    return (models, extras), []

loaded, missing = load_artifacts()
if loaded is None:
    st.warning("Model files have not been generated yet.")
    st.code("pip install -r requirements.txt\npython train_models.py\nstreamlit run app.py", language="bash")
    st.caption("Run the training command once. It creates the two ML and two DL model files in the models folder.")
    st.stop()
models, extras = loaded

with st.sidebar:
    st.header("Prediction settings")
    selected_model = st.selectbox("Choose prediction model", MODEL_OPTIONS)
    st.caption("The selected model is used for the prediction below.")

st.subheader("Patient information")
with st.form("patient_form"):
    left, right = st.columns(2)
    with left:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)
        sex_label = st.selectbox("Sex", ["Male", "Female"])
        cp_label = st.selectbox("Chest pain type", ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"])
        trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=50, max_value=250, value=120)
        chol = st.number_input("Serum cholesterol (mg/dl)", min_value=50, max_value=700, value=200)
        fbs_label = st.selectbox("Fasting blood sugar > 120 mg/dl?", ["No", "Yes"])
        restecg_label = st.selectbox("Resting ECG", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
    with right:
        thalach = st.number_input("Maximum heart rate achieved", min_value=50, max_value=250, value=150)
        exang_label = st.selectbox("Exercise-induced angina?", ["No", "Yes"])
        oldpeak = st.number_input("ST depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope_label = st.selectbox("Slope of peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"])
        ca = st.selectbox("Number of major vessels (ca)", [0, 1, 2, 3, 4])
        thal_label = st.selectbox("Thalassemia (thal)", ["Normal", "Fixed defect", "Reversible defect"])
    submitted = st.form_submit_button("Predict heart disease risk", type="primary", use_container_width=True)

if submitted:
    row = {
        "age": age, "sex": 1 if sex_label == "Male" else 0,
        "cp": ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"].index(cp_label),
        "trestbps": trestbps, "chol": chol, "fbs": 1 if fbs_label == "Yes" else 0,
        "restecg": ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"].index(restecg_label),
        "thalach": thalach, "exang": 1 if exang_label == "Yes" else 0,
        "oldpeak": oldpeak, "slope": ["Upsloping", "Flat", "Downsloping"].index(slope_label),
        "ca": ca, "thal": ["Normal", "Fixed defect", "Reversible defect"].index(thal_label) + 1,
    }
    input_df = pd.DataFrame([row], columns=extras["columns"])
    model = models[selected_model]
    if selected_model in ("Logistic Regression", "Random Forest"):
        probability = float(model.predict_proba(input_df)[0, 1])
    else:
        scaled = extras["scaler"].transform(extras["imputer"].transform(input_df)).astype("float32")
        model_input = scaled if selected_model == "Artificial Neural Network (ANN)" else scaled[..., np.newaxis]
        probability = float(model.predict(model_input, verbose=0).ravel()[0])
    prediction = int(probability >= 0.5)
    st.divider()
    st.subheader("Prediction result")
    col1, col2 = st.columns(2)
    with col1:
        if prediction == 1:
            st.error("Model output: Heart disease indicator positive")
        else:
            st.success("Model output: Heart disease indicator negative")
    with col2:
        st.metric("Model-estimated positive-class probability", f"{probability * 100:.1f}%")
    st.caption(f"Selected model: {selected_model}. This probability is a model output, not a clinically validated risk estimate.")
    with st.expander("View submitted patient parameters"):
        st.dataframe(input_df, use_container_width=True)

metrics_path = MODEL_DIR / "evaluation_metrics.json"
if metrics_path.exists():
    with st.expander("View model evaluation results"):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.caption(metrics.get("note", ""))
        metric_df = pd.DataFrame(metrics["models"]).T
        st.dataframe(metric_df, use_container_width=True)

st.divider()
st.caption("Dataset: heart.csv | Models: Logistic Regression, Random Forest, ANN and 1D-CNN | For academic demonstration only.")
