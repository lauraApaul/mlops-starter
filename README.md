# MLOps Starter Project

A GitHub-ready MLOps project that trains a churn prediction model, tracks experiments with MLflow, versions data with DVC, serves predictions with FastAPI, and runs tests in GitHub Actions.

## Why this is good for GitHub

This repo shows practical MLOps skills:
- reproducible training pipeline
- experiment tracking with MLflow
- dataset/model versioning with DVC
- API deployment with FastAPI
- testing with pytest
- CI with GitHub Actions
- containerization with Docker

## Project structure

```text
mlops-starter/
├── .github/workflows/ci.yml
├── api/
│   └── main.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── tests/
│   ├── test_features.py
│   └── test_api.py
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── sample_input.json
```

## Use case

This project predicts whether a telecom customer is likely to churn.

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate    # macOS/Linux
# .venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Run training

```bash
python src/train.py
```

That will:
- create a synthetic churn dataset if none exists
- preprocess it
- train a logistic regression model
- evaluate it
- save the model to `models/model.pkl`
- log metrics and artifacts to MLflow

## Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Open:
- API docs: `http://127.0.0.1:8000/docs`
- health check: `http://127.0.0.1:8000/health`

## Example prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @sample_input.json
```

## MLflow

Start the UI:

```bash
mlflow ui --backend-store-uri mlruns --port 5000
```

Then open `http://127.0.0.1:5000`.

MLflow is commonly used for experiment tracking and supports project packaging and local/server-based tracking. citeturn930404search12turn930404search20

## DVC

Initialize DVC once in your repo:

```bash
git init
dvc init
```

Then track datasets or model artifacts:

```bash
dvc add data/raw/churn.csv
git add data/raw/churn.csv.dvc .gitignore
git commit -m "Track raw data with DVC"
```

DVC is designed for versioning ML data and artifacts with a Git-like workflow. citeturn930404search1

## Docker

Build and run:

```bash
docker build -t mlops-starter .
docker run -p 8000:8000 mlops-starter
```

FastAPI’s official docs include container-based deployment using the official Python image. citeturn930404search14turn930404search2

## GitHub Actions

The included workflow runs:
- linting
- unit tests

GitHub Actions supports automated Python build and test workflows for repositories. citeturn930404search3turn930404search19

## Ideas to improve later

- replace synthetic data with a real Kaggle dataset
- add model drift checks
- deploy the API to Render or Railway
- add pre-commit hooks
- use a cloud MLflow backend
- add monitoring with Evidently

## How to present this on your resume

**MLOps Churn Prediction System**  
Built an end-to-end MLOps pipeline for customer churn prediction using Python, scikit-learn, MLflow, DVC, FastAPI, Docker, and GitHub Actions. Implemented reproducible training, experiment tracking, API-based inference, automated tests, and CI for production-style ML workflows.
