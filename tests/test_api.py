
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_prediction_endpoint():

    sample_patient = {
        "Pregnancies": 2,
        "Glucose": 145,
        "BloodPressure": 80,
        "SkinThickness": 25,
        "Insulin": 130,
        "BMI": 32.5,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 55
    }

    response = client.post(
        "/predict",
        json=sample_patient
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]

    assert result["result"] in [
        "Diabetes Detected",
        "No Diabetes Detected"
    ]

    assert 0 <= result["probability"] <= 1
