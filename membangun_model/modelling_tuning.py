import pandas as pd
import os
import mlflow
import mlflow.sklearn
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================
# DAGSHUB + MLFLOW INIT
# =====================
import dagshub
import mlflow
import mlflow.sklearn

dagshub.init(
    repo_owner="devina.23208",
    repo_name="Eksperimen_SML_DevinaGusriani",
    mlflow=True
)

mlflow.set_experiment("Obesity_Classification_RF_Advance")

# =====================
# LOAD DATASET
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "obesity_clean.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# =====================
# SPLIT FEATURE & TARGET
# =====================
X = df.drop(columns=["Label"])
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =====================
# MODEL & HYPERPARAMETER GRID
# =====================
rf = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring="f1_macro",
    n_jobs=-1
)

# =====================
# TRAINING + LOGGING
# =====================
with mlflow.start_run(run_name="RandomForest_GridSearch"):

    # Train
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    # Predict
    y_pred = best_model.predict(X_test)

    # =====================
    # METRICS (MANUAL LOGGING)
    # =====================
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    # Log params (BEST PARAMS)
    for param, value in grid_search.best_params_.items():
        mlflow.log_param(param, value)

    # Log metrics
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision_macro", prec)
    mlflow.log_metric("recall_macro", rec)
    mlflow.log_metric("f1_macro", f1)

    # =====================
    # ARTEFAK 1: CONFUSION MATRIX (PNG)
    # =====================
    disp = ConfusionMatrixDisplay.from_estimator(
        best_model,
        X_test,
        y_test
    )
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()

    mlflow.log_artifact("confusion_matrix.png")

    # =====================
    # ARTEFAK 2: CLASSIFICATION REPORT (TXT)
    # =====================
    report = classification_report(y_test, y_pred)

    with open("classification_report.txt", "w") as f:
        f.write(report)

    mlflow.log_artifact("classification_report.txt")

    # =====================
    # LOG MODEL
    # =====================
    mlflow.sklearn.log_model(
        best_model,
        artifact_path="model"
    )

    print("Training & tuning selesai.")
    print("Best params:", grid_search.best_params_)
    print("F1-score:", f1)

