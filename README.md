# Heart Disease Prediction using Machine Learning and Deep Learning

An academic binary-classification project using the `heart.csv` dataset and a Streamlit interface. The project is organized around exactly four selected models:

## Models

**Machine Learning**
1. Logistic Regression
2. Random Forest

**Deep Learning**
3. Artificial Neural Network (ANN)
4. 1D Convolutional Neural Network (1D-CNN)

The 1D-CNN is included as an experimental deep-learning model for the 13-feature tabular input. Compare its hold-out performance with the other models rather than assuming it will perform better.

## Project contents

- `heart.csv` — dataset (303 rows, 13 input features and `target` label)
- `train_models.py` — trains all four models and saves their artifacts and evaluation metrics
- `app.py` — Streamlit app; lets the user choose one of the four trained models
- `models/` — generated model files, scaler/imputer and evaluation report (created after training)
- `Heart_disease_prediction.ipynb` — original notebook supplied with the source repository (kept as reference; the updated app and training script use only the four selected models)
- `heart_disease_model.pkl`, `model_columns.pkl` — original Random Forest app artifacts retained for reference; the updated app uses the new `models/` folder

## Setup (Windows)

Use Python 3.10 or 3.11 in a virtual environment. TensorFlow compatibility depends on your Python version and operating system.

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the four models

Run this once from the project folder:

```bash
python train_models.py
```

The script uses a stratified 80/20 train-test split with `random_state=42`. It saves the trained models and a JSON evaluation report in `models/`. All metrics shown in the app come from this held-out test split. Do not compare these results with metrics generated using a different split as if they were directly equivalent.

## Run the application

```bash
streamlit run app.py
```

Choose a model in the sidebar, enter the 13 patient parameters and submit the form. The application displays the model's binary output and positive-class probability.

## Important notes

- The dataset contains 303 records and 13 predictors. `target` is the binary label (0 or 1).
- The four models are trained by `train_models.py`; the generated model artifacts are not included in the source ZIP because they depend on the local TensorFlow/Python environment. Run the training command after installing requirements.
- A 1D-CNN on tabular clinical data is an experimental comparison, not automatically an appropriate or superior architecture. Discuss its limitations honestly.
- The dataset and model are for academic learning only. The app is not a medical device, has not been clinically validated, and must not be used for diagnosis or treatment decisions.
