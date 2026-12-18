
import os
import yaml
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

# Load parameters
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Load prepared datasets
train_data = pd.read_csv("data/train.csv")

X_train = train_data.drop(columns=["num"])
y_train = train_data["num"]

# Feature groups from original notebook
numerical_features = [
    "age", "trestbps", "chol",
    "thalch", "oldpeak", "ca"
]

categorical_features = [
    "sex", "dataset", "cp", "fbs",
    "restecg", "exang", "slope", "thal"
]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Model configurations
models = {
    "Random Forest": RandomForestClassifier(
        **params["models"]["random_forest"]
    ),

    "XGBoost": XGBClassifier(
        **params["models"]["xgboost"]
    )
}

os.makedirs("models", exist_ok=True)

# Train and save both models
for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(pipeline, f"models/{filename}")

    print(f"{name} trained and saved successfully!")

print("All models trained successfully!")
