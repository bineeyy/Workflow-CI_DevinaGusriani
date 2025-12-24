import pandas as pd
import os
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =====================
# SET EXPERIMENT 
# =====================
mlflow.set_experiment("Obesity_Classification_RF")
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# =====================
# LOAD DATASET 
# =====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "obesity_clean.csv")

print("Mencari dataset di:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

# =====================
# SPLIT FEATURE & TARGET
# =====================

TARGET_COLUMN = "Label"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# =====================
# SPLIT TRAIN - TEST
# =====================

TARGET_COLUMN = "Label"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y  # penting untuk klasifikasi
)

with mlflow.start_run():

    # =====================
    # MODEL
    # =====================
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    # =====================
    # PREDICTION
    # =====================
    y_pred = rf_model.predict(X_test)

    # =====================
    # METRICS
    # =====================
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    # =====================
    # MANUAL LOGGING
    # =====================
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 10)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)

    # =====================
    # LOG MODEL
    # =====================
    mlflow.sklearn.log_model(
        rf_model,
        artifact_path="random_forest_model"
    )

    print("Training selesai & logged ke MLflow")


