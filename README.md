# Diabetes Prediction Web Application

A Flask web app that predicts diabetes risk from basic clinical inputs, using
a Random Forest model trained on the Kaggle "Diabetes Prediction Dataset"
(100,000 records). Built as a college ML project — the model training is in
`diabetespredictionmodel.py`; this repo is the web app around it.

## Model

- **Algorithm:** Random Forest Classifier (scikit-learn defaults, no
  cross-validation / hyperparameter tuning — chosen as the best-performing
  configuration among the models compared in the notebook).
- **Features:** 6 raw numeric fields (age, hypertension, heart disease, BMI,
  HbA1c level, blood glucose level) plus one-hot encoded gender, smoking
  history, and an engineered age-group bucket — 18 features total.
- **Class balancing:** SMOTE applied to the training split only.
- **Test-set performance:** ~95.7% accuracy, ~76.4% precision, ~74.7% recall,
  ~75.5% F1, ~96.2% ROC AUC (see the Performance page for the exact numbers
  and charts, regenerated live from `models/model.pkl`).

## Project Structure

```
app.py                     Flask routes
generate_assets.py         Regenerates all EDA/performance charts + metrics.json
models/
    model.pkl              Trained Random Forest
    scaler.pkl              StandardScaler fit on the training split
    metrics.json            Evaluation metrics + dataset summary (generated)
utils/
    predictor.py            Builds the model's exact feature vector & runs inference
    bmi.py                  BMI calculation helpers
dataset/
    diabetes_prediction_dataset.csv
templates/                 Jinja2 templates (Bootstrap 5 UI)
static/
    css/, js/               Frontend styling & interactivity
    img/eda/                15 EDA charts (chart_01.png … chart_15.png)
    img/performance/        Confusion matrix, ROC curve, feature importance
```

## Running Locally

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`.

## Regenerating Charts & Metrics

If you retrain the model or update the dataset, regenerate every chart and
the metrics file with:

```bash
python generate_assets.py
```

This reproduces the notebook's exact preprocessing (age-group binning,
one-hot encoding, train/test split) and re-renders:
- 15 EDA charts → `static/img/eda/`
- Confusion matrix, ROC curve, feature importance → `static/img/performance/`
- `models/metrics.json` (accuracy, precision, recall, F1, ROC AUC, confusion
  matrix, dataset summary) — read by the Insights and Performance pages.

## Pages

| Route          | Description                                            |
|----------------|----------------------------------------------------------|
| `/`            | Landing page                                            |
| `/prediction`  | Risk prediction form → real model inference              |
| `/insights`    | 15 EDA charts (univariate / bivariate / multivariate)     |
| `/performance` | Real evaluation metrics & charts for the trained model    |
| `/bmi`         | BMI calculator                                           |
| `/about`       | Project overview                                          |

## Disclaimer

This tool is for educational purposes only and is not a substitute for
professional medical advice.
