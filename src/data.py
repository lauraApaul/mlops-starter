from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import RAW_DATA_PATH
from utils import ensure_dir


def generate_synthetic_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    tenure_months = rng.integers(1, 72, size=n_samples)
    monthly_charges = rng.normal(70, 25, size=n_samples).clip(18, 150)
    support_calls = rng.integers(0, 8, size=n_samples)
    contract_type = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.20])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], size=n_samples, p=[0.35, 0.50, 0.15])
    paperless_billing = rng.choice([True, False], size=n_samples, p=[0.7, 0.3])
    total_charges = (tenure_months * monthly_charges + rng.normal(0, 120, size=n_samples)).clip(20, None)

    churn_score = (
        1.2 * (contract_type == "Month-to-month")
        + 0.9 * (internet_service == "Fiber optic")
        + 0.22 * support_calls
        + 0.012 * monthly_charges
        - 0.018 * tenure_months
        + 0.4 * paperless_billing.astype(int)
        + rng.normal(0, 0.6, size=n_samples)
    )
    churn = (churn_score > 1.8).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "contract_type": contract_type,
            "internet_service": internet_service,
            "support_calls": support_calls,
            "paperless_billing": paperless_billing,
            "churn": churn,
        }
    )


def load_or_create_data(path: Path = RAW_DATA_PATH, n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)

    ensure_dir(path.parent)
    df = generate_synthetic_data(n_samples=n_samples, random_state=random_state)
    df.to_csv(path, index=False)
    return df
