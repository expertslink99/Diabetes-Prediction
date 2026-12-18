
import os
import yaml
import joblib
import hashlib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==========================================
# 1. LOAD PARAMETERS
# ==========================================

with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

mlflow.set_tracking_uri(
    params["mlflow"]["tracking_uri"]
)

mlflow.set_experiment(
    params["mlflow"]["experiment_name"]
)

client = MlflowClient()

# ==========================================
# 2. LOAD TEST DATA
# ==========================================

test_data = pd.read_csv("data/test.csv")

X_test = test_data.drop(columns=["num"])
y_test = test_data["num"]

# Dataset fingerprint
with open("data/test.csv", "rb") as f:
    dataset_hash = hashlib.sha256(f.read()).hexdigest()

# ==========================================
# 3. MODEL FILES
# ==========================================

model_files = {
    "Random Forest": {
        "path": "models/random_forest.pkl",
        "registry": "HeartDiseaseRandomForest"
    },

    "XGBoost": {
        "path": "models/xgboost.pkl",
        "registry": "HeartDiseaseXGBoost"
    }
}

results = []

# ==========================================
# 4. EVALUATE AND REGISTER MODELS
# ==========================================

for name, config in model_files.items():

    model = joblib.load(config["path"])

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    classifier = model.named_steps["classifier"]

    model_params = {
        key: str(value)
        for key, value in classifier.get_params().items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }

    # ======================================
    # MLFLOW RUN
    # ======================================

    with mlflow.start_run(run_name=name) as run:

        mlflow.log_params(model_params)

        mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "model_name": name,
            "dataset_sha256": dataset_hash,
            "target": "num",
            "model_type": "classification"
        })

        # Register model and create a new version
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="heart_disease_model",
            registered_model_name=config["registry"]
        )

        print("\nModel:", name)
        print("Run ID:", run.info.run_id)
        print("Registered model:", config["registry"])
        print("Model version:", model_info.registered_model_version)

        # Set champion alias
        if model_info.registered_model_version:

            client.set_registered_model_alias(
                config["registry"],
                "champion",
                str(model_info.registered_model_version)
            )

    results.append({
        "Model": name,
        **metrics
    })

# ==========================================
# 5. SAVE EVALUATION RESULTS
# ==========================================

os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/metrics.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON:")
print(results_df.to_string(index=False))

print("\nMLflow model registration completed!")
