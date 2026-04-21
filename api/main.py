from __future__ import annotations

from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

from predict import predict_one  # noqa: E402

app = FastAPI(title="MLOps Churn Prediction API", version="1.0.0")


class PredictionRequest(BaseModel):
    tenure_months: int = Field(..., ge=0)
    monthly_charges: float = Field(..., ge=0)
    total_charges: float = Field(..., ge=0)
    contract_type: str
    internet_service: str
    support_calls: int = Field(..., ge=0)
    paperless_billing: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        return predict_one(request.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
