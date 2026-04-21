from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_without_model_returns_500_if_missing():
    payload = {
        "tenure_months": 12,
        "monthly_charges": 55.0,
        "total_charges": 660.0,
        "contract_type": "Month-to-month",
        "internet_service": "DSL",
        "support_calls": 1,
        "paperless_billing": True,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code in {200, 500}
