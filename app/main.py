
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Diabetes Prediction API",
    description="Machine Learning API for Diabetes Prediction using XGBoost",
    version="1.0"
)

# Load trained XGBoost model
model = joblib.load("best_xgboost_model.pkl")


class PatientData(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


@app.get("/")
def home():
    return {
        "message": "Diabetes Prediction API is running",
        "model": "XGBoost"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(data: PatientData):

    patient_df = pd.DataFrame([data.model_dump()])

    prediction = int(model.predict(patient_df)[0])

    probability = float(
        model.predict_proba(patient_df)[0][1]
    )

    result = (
        "Diabetes Detected"
        if prediction == 1
        else "No Diabetes Detected"
    )

    return {
        "prediction": prediction,
        "result": result,
        "probability": round(probability, 4)
    }
