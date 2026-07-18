"""
generate_assets.py
------------------
Regenerates every static chart used by the web app (EDA charts on the
Insights page + evaluation charts on the Performance page) directly from
``dataset/diabetes_prediction_dataset.csv`` and the trained artifacts in
``models/``.

This mirrors, chart-for-chart, the exploratory data analysis and model
evaluation performed in ``diabetespredictionmodel.py`` (the original
Colab notebook export), so the numbers and plots shown in the web app
are always traceable back to the actual training pipeline rather than
placeholder values.

Run this once after (re)training the model:

    python generate_assets.py

Outputs:
    static/img/eda/chart_01.png ... chart_15.png
    static/img/performance/confusion_matrix.png
    static/img/performance/roc_curve.png
    static/img/performance/feature_importance.png
    models/metrics.json   (accuracy / precision / recall / f1 / roc-auc / confusion matrix)
"""

from __future__ import annotations

import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "diabetes_prediction_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
EDA_DIR = os.path.join(BASE_DIR, "static", "img", "eda")
PERF_DIR = os.path.join(BASE_DIR, "static", "img", "performance")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")

os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(PERF_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"

AGE_BINS = [0, 18, 30, 45, 60, 75, 100]
AGE_LABELS = ["Child", "Young Adult", "Adult", "Middle Aged", "Senior", "Elderly"]


def save(fig_path: str) -> None:
    plt.savefig(fig_path)
    plt.close()


def build_eda_charts(df: pd.DataFrame) -> None:
    """Reproduce the 15 EDA charts from the training notebook."""

    # Chart 1 - Target distribution
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x="diabetes", data=df, palette="viridis")
    plt.title("Distribution of Diabetes Cases", fontsize=16, fontweight="bold")
    plt.xlabel("Diabetes")
    plt.ylabel("Number of Patients")
    for container in ax.containers:
        ax.bar_label(container)
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    save(f"{EDA_DIR}/chart_01.png")

    # Chart 2 - Age distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="age", bins=30, kde=True, color="steelblue")
    plt.title("Distribution of Patient Age", fontsize=16, fontweight="bold")
    plt.xlabel("Age (Years)")
    plt.ylabel("Number of Patients")
    save(f"{EDA_DIR}/chart_02.png")

    # Chart 3 - BMI distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="bmi", bins=30, kde=True, color="darkorange")
    plt.title("Distribution of Body Mass Index (BMI)", fontsize=16, fontweight="bold")
    plt.xlabel("BMI")
    plt.ylabel("Number of Patients")
    save(f"{EDA_DIR}/chart_03.png")

    # Chart 4 - Blood glucose distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="blood_glucose_level", bins=30, kde=True, color="crimson")
    plt.title("Distribution of Blood Glucose Levels", fontsize=16, fontweight="bold")
    plt.xlabel("Blood Glucose Level (mg/dL)")
    plt.ylabel("Number of Patients")
    save(f"{EDA_DIR}/chart_04.png")

    # Chart 5 - HbA1c distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="HbA1c_level", bins=30, kde=True, color="mediumseagreen")
    plt.title("Distribution of HbA1c Levels", fontsize=16, fontweight="bold")
    plt.xlabel("HbA1c Level (%)")
    plt.ylabel("Number of Patients")
    save(f"{EDA_DIR}/chart_05.png")

    # Chart 6 - Gender vs Diabetes
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(data=df, x="gender", hue="diabetes", palette="Set2")
    plt.title("Diabetes Distribution by Gender", fontsize=16, fontweight="bold")
    plt.xlabel("Gender")
    plt.ylabel("Number of Patients")
    plt.legend(title="Diabetes", labels=["Non-Diabetic", "Diabetic"])
    for container in ax.containers:
        ax.bar_label(container)
    save(f"{EDA_DIR}/chart_06.png")

    # Chart 7 - Smoking history vs Diabetes
    plt.figure(figsize=(12, 6))
    ax = sns.countplot(data=df, x="smoking_history", hue="diabetes", palette="Set2")
    plt.title("Diabetes Distribution by Smoking History", fontsize=16, fontweight="bold")
    plt.xlabel("Smoking History")
    plt.ylabel("Number of Patients")
    plt.legend(title="Diabetes", labels=["Non-Diabetic", "Diabetic"])
    plt.xticks(rotation=20)
    for container in ax.containers:
        ax.bar_label(container)
    save(f"{EDA_DIR}/chart_07.png")

    # Chart 8 - Hypertension vs Diabetes
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(data=df, x="hypertension", hue="diabetes", palette="Set2")
    plt.title("Diabetes Distribution by Hypertension Status", fontsize=16, fontweight="bold")
    plt.xlabel("Hypertension")
    plt.ylabel("Number of Patients")
    plt.xticks([0, 1], ["No Hypertension", "Hypertension"])
    plt.legend(title="Diabetes", labels=["Non-Diabetic", "Diabetic"])
    for container in ax.containers:
        ax.bar_label(container)
    save(f"{EDA_DIR}/chart_08.png")

    # Chart 9 - Heart disease vs Diabetes
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(data=df, x="heart_disease", hue="diabetes", palette="Set2")
    plt.title("Diabetes Distribution by Heart Disease Status", fontsize=16, fontweight="bold")
    plt.xlabel("Heart Disease")
    plt.ylabel("Number of Patients")
    plt.xticks([0, 1], ["No Heart Disease", "Heart Disease"])
    plt.legend(title="Diabetes", labels=["Non-Diabetic", "Diabetic"])
    for container in ax.containers:
        ax.bar_label(container)
    save(f"{EDA_DIR}/chart_09.png")

    # Chart 10 - Age by Diabetes
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x="diabetes", y="age", hue="diabetes", palette="Set2", legend=False)
    plt.title("Age Distribution by Diabetes Status", fontsize=16, fontweight="bold")
    plt.xlabel("Diabetes")
    plt.ylabel("Age (Years)")
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    save(f"{EDA_DIR}/chart_10.png")

    # Chart 11 - BMI by Diabetes
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x="diabetes", y="bmi", hue="diabetes", palette="Set1", legend=False)
    plt.title("BMI Distribution by Diabetes Status", fontsize=16, fontweight="bold")
    plt.xlabel("Diabetes")
    plt.ylabel("Body Mass Index (BMI)")
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    save(f"{EDA_DIR}/chart_11.png")

    # Chart 12 - Blood glucose by Diabetes
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x="diabetes", y="blood_glucose_level", hue="diabetes", palette="Set2", legend=False)
    plt.title("Blood Glucose Level Distribution by Diabetes Status", fontsize=16, fontweight="bold")
    plt.xlabel("Diabetes")
    plt.ylabel("Blood Glucose Level (mg/dL)")
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    save(f"{EDA_DIR}/chart_12.png")

    # Chart 13 - HbA1c by Diabetes
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x="diabetes", y="HbA1c_level", hue="diabetes", palette="Set1", legend=False)
    plt.title("HbA1c Level Distribution by Diabetes Status", fontsize=16, fontweight="bold")
    plt.xlabel("Diabetes")
    plt.ylabel("HbA1c Level (%)")
    plt.xticks([0, 1], ["Non-Diabetic", "Diabetic"])
    save(f"{EDA_DIR}/chart_13.png")

    # Chart 14 - Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, square=True)
    plt.title("Correlation Heatmap of Numerical Features", fontsize=16, fontweight="bold")
    save(f"{EDA_DIR}/chart_14.png")

    # Chart 15 - Pair plot (sampled for render speed on 100k rows)
    sample_cols = ["age", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
    sample_df = df[sample_cols].sample(n=min(2000, len(df)), random_state=42)
    pair_grid = sns.pairplot(sample_df, hue="diabetes", palette="Set1", plot_kws={"alpha": 0.5, "s": 18})
    pair_grid.fig.suptitle("Pair Plot of Key Numerical Features", y=1.02, fontsize=16, fontweight="bold")
    pair_grid.savefig(f"{EDA_DIR}/chart_15.png", bbox_inches="tight")
    plt.close("all")


def build_performance_assets(df: pd.DataFrame) -> dict:
    """Recreate the train/test split + evaluate the saved Random Forest
    (trained without cross-validation / hyperparameter tuning, per the
    'ML Model - 3 Random Forest Classifier' section of the notebook,
    *before* the GridSearchCV step) and render its evaluation charts."""

    work_df = df.copy()
    work_df["age_group"] = pd.cut(
        work_df["age"], bins=AGE_BINS, labels=AGE_LABELS, include_lowest=True
    )
    work_df = pd.get_dummies(
        work_df, columns=["gender", "smoking_history", "age_group"], drop_first=True, dtype=int
    )

    x = work_df.drop("diabetes", axis=1)
    y = work_df["diabetes"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = joblib.load(MODEL_PATH)

    prediction = model.predict(x_test_scaled)
    proba = model.predict_proba(x_test_scaled)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, prediction)) * 100, 2),
        "precision": round(float(precision_score(y_test, prediction)) * 100, 2),
        "recall": round(float(recall_score(y_test, prediction)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, prediction)) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_test, proba)) * 100, 2),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "n_features": int(x.shape[1]),
        "feature_names": list(x.columns),
    }

    # Confusion matrix
    cm = confusion_matrix(y_test, prediction)
    metrics["confusion_matrix"] = cm.tolist()

    plt.figure(figsize=(6, 5.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-Diabetic", "Diabetic"],
        yticklabels=["Non-Diabetic", "Diabetic"],
        cbar=False,
    )
    plt.title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    save(f"{PERF_DIR}/confusion_matrix.png")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(6, 5.4))
    plt.plot(fpr, tpr, color="#2563EB", linewidth=2.4, label=f"ROC AUC = {metrics['roc_auc']:.2f}%")
    plt.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve", fontsize=15, fontweight="bold")
    plt.legend(loc="lower right")
    save(f"{PERF_DIR}/roc_curve.png")

    # Feature importance
    importances = model.feature_importances_
    feat_series = pd.Series(importances, index=x.columns).sort_values(ascending=True).tail(12)
    plt.figure(figsize=(7, 6))
    feat_series.plot(kind="barh", color="#3B82F6")
    plt.title("Top Feature Importances (Random Forest)", fontsize=15, fontweight="bold")
    plt.xlabel("Relative Importance")
    save(f"{PERF_DIR}/feature_importance.png")

    return metrics


def main() -> None:
    df = pd.read_csv(DATASET_PATH)
    df = df.drop_duplicates()

    build_eda_charts(df)
    metrics = build_performance_assets(df)

    dataset_summary = {
        "total_records": int(len(df)),
        "average_age": round(float(df["age"].mean()), 1),
        "average_bmi": round(float(df["bmi"].mean()), 1),
        "diabetes_prevalence": round(float(df["diabetes"].mean()) * 100, 1),
        "diabetic_count": int(df["diabetes"].sum()),
        "non_diabetic_count": int((df["diabetes"] == 0).sum()),
    }
    metrics["dataset_summary"] = dataset_summary

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("Assets generated successfully.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
