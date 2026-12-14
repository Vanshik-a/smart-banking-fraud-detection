# Smart Banking Fraud Management System

## Setup
    pip install -r requirements.txt

Keep `data/creditcard.csv` in the `data/` folder (only needed for training scripts and make_samples.py).

## Run the API
    uvicorn app:app --reload
Open http://127.0.0.1:8000/docs  (interactive Swagger UI - use this in the viva demo)

## Endpoints
- GET  /health        service + model status
- POST /predict       one transaction (30 features as JSON) -> FRAUD / LEGITIMATE + probability
- POST /predict-csv   upload CSV of transactions -> batch results
- GET  /transactions  last stored predictions from SQLite (fraud.db)

## Run tests
    python -m pytest -v

## Demo data
    python make_samples.py     # creates sample_fraud.json, sample_legit.json, sample_upload.csv

## Files
- day2_project.py / day3_model.py : data prep, training, threshold, SHAP, saving model
- fraud_prediction.py             : standalone prediction script
- predict.py   : loads model/scaler/threshold, scores transactions
- database.py  : SQLite (uploads + predictions tables)
- app.py       : FastAPI service with validation
- tests/       : pytest suite
