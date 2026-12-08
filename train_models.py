"""Train the project's four selected models: Logistic Regression, Random Forest,
ANN and 1D-CNN. Run: python train_models.py

Dataset: heart.csv (UCI Cleveland-style heart disease dataset, 303 rows).
This script uses one stratified hold-out split for a comparable evaluation.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "heart.csv"
ARTIFACTS = BASE / "models"
ARTIFACTS.mkdir(exist_ok=True)
TARGET = "target"
RANDOM_STATE = 42


def metrics_for(y_true, y_pred, y_prob):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("heart.csv was not found. Keep it beside train_models.py.")

    data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    if TARGET not in data.columns:
        raise ValueError("The dataset must contain a 'target' column.")
    data = data.dropna(subset=[TARGET]).copy()
    X = data.drop(columns=[TARGET]).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data[TARGET], errors="coerce").astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary target values 0 and 1.")

    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Classical ML models. Scaling is included in the Logistic Regression pipeline.
    ml_models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                              class_weight="balanced", min_samples_leaf=2)),
        ]),
    }

    results = {
        "dataset": {"rows": int(len(data)), "features": int(X.shape[1]),
                    "feature_names": feature_names, "target": TARGET,
                    "test_size": 0.20, "random_state": RANDOM_STATE},
        "models": {},
        "note": "Metrics are from one stratified 80/20 hold-out split; results may vary with dataset/version. Educational demonstration only.",
    }

    for name, model in ml_models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        key = "logistic_regression" if name == "Logistic Regression" else "random_forest"
        joblib.dump(model, ARTIFACTS / f"{key}.joblib")
        results["models"][name] = metrics_for(y_test, pred, prob)
        print(f"{name}: {results['models'][name]}")

    # Deep learning models. TensorFlow is intentionally imported here so users
    # can still run/import the ML code without TensorFlow installed.
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is required to train ANN and 1D-CNN. Install dependencies with:\n"
            "  pip install -r requirements.txt\nThen run python train_models.py again."
        ) from exc

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    X_train_scaled = scaler.fit_transform(X_train_imp).astype("float32")
    X_test_scaled = scaler.transform(X_test_imp).astype("float32")
    joblib.dump(imputer, ARTIFACTS / "dl_imputer.joblib")
    joblib.dump(scaler, ARTIFACTS / "dl_scaler.joblib")

    # ANN: dense layers learn nonlinear relationships among the 13 clinical features.
    ann = keras.Sequential([
        layers.Input(shape=(X_train_scaled.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.15),
        layers.Dense(1, activation="sigmoid"),
    ], name="heart_disease_ann")
    ann.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss="binary_crossentropy", metrics=["accuracy"])
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                               restore_best_weights=True)
    ann.fit(X_train_scaled, y_train, validation_split=0.20, epochs=120,
            batch_size=16, callbacks=[early_stop], verbose=0)
    ann_prob = ann.predict(X_test_scaled, verbose=0).ravel()
    ann_pred = (ann_prob >= 0.5).astype(int)
    ann.save(ARTIFACTS / "ann.keras")
    results["models"]["Artificial Neural Network (ANN)"] = metrics_for(y_test, ann_pred, ann_prob)
    print(f"ANN: {results['models']['Artificial Neural Network (ANN)']}")

    # 1D-CNN: treats the ordered feature vector as a one-dimensional signal.
    cnn = keras.Sequential([
        layers.Input(shape=(X_train_scaled.shape[1], 1)),
        layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(16, kernel_size=3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(1, activation="sigmoid"),
    ], name="heart_disease_1d_cnn")
    cnn.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss="binary_crossentropy", metrics=["accuracy"])
    cnn.fit(X_train_scaled[..., np.newaxis], y_train, validation_split=0.20,
            epochs=120, batch_size=16, callbacks=[early_stop], verbose=0)
    cnn_prob = cnn.predict(X_test_scaled[..., np.newaxis], verbose=0).ravel()
    cnn_pred = (cnn_prob >= 0.5).astype(int)
    cnn.save(ARTIFACTS / "cnn_1d.keras")
    results["models"]["1D Convolutional Neural Network (1D-CNN)"] = metrics_for(y_test, cnn_pred, cnn_prob)
    print(f"1D-CNN: {results['models']['1D Convolutional Neural Network (1D-CNN)']}")

    with open(ARTIFACTS / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    joblib.dump(feature_names, ARTIFACTS / "feature_columns.joblib")
    print(f"\nAll four models trained. Artifacts saved in: {ARTIFACTS}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":
    main()
