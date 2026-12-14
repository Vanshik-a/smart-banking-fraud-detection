"""Smart Banking Fraud Management System - FastAPI service."""
import io
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import ConfigDict, create_model

import database
import predict

MAX_UPLOAD_BYTES = 5 * 1024 * 1024   # 5 MB
MAX_ROWS = 10_000

app = FastAPI(title="Smart Banking Fraud Management System", version="1.0")
database.init_db()

# Request schema built from the 30 model features; unknown fields are rejected.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid"),
    **{f: (float, ...) for f in predict.FEATURES},
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "threshold": predict.threshold}


@app.post("/predict")
def predict_one(tx: Transaction):
    features = tx.model_dump()
    prob, label = predict.predict_transaction(features)
    record_id = database.save_prediction(
        "api", features["Amount"], prob, label, predict.threshold, features)
    return {"record_id": record_id, "prediction": label,
            "fraud_probability": round(prob, 4), "threshold": predict.threshold}


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 5 MB).")
    if not content.strip():
        raise HTTPException(400, "Uploaded file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        raise HTTPException(400, "Malformed CSV file.")
    if df.empty:
        raise HTTPException(400, "CSV contains no data rows.")
    if len(df) > MAX_ROWS:
        raise HTTPException(413, f"Too many rows (max {MAX_ROWS}).")

    df = df.drop(columns=["Class"], errors="ignore")   # allow the original dataset format
    missing = [c for c in predict.FEATURES if c not in df.columns]
    extra = [c for c in df.columns if c not in predict.FEATURES]
    if missing:
        raise HTTPException(422, f"Missing columns: {missing}")
    if extra:
        raise HTTPException(422, f"Unexpected columns: {extra}")
    try:
        df = df[predict.FEATURES].astype(float)
    except (ValueError, TypeError):
        raise HTTPException(422, "All feature columns must be numeric.")
    if df.isnull().any().any():
        raise HTTPException(422, "CSV contains missing values.")

    probs, labels = predict.predict_dataframe(df)
    fraud_count = sum(l == "FRAUD" for l in labels)
    upload_id = database.save_upload(file.filename, len(df), fraud_count)
    for (_, row), p, l in zip(df.iterrows(), probs, labels):
        database.save_prediction("csv", float(row["Amount"]), float(p), l,
                                 predict.threshold, row.to_dict(), upload_id)
    return {"upload_id": upload_id, "total_transactions": len(df),
            "fraud_detected": fraud_count,
            "results": [{"row": i, "prediction": l, "fraud_probability": round(float(p), 4)}
                        for i, (p, l) in enumerate(zip(probs, labels))][:100]}


@app.get("/transactions")
def history(limit: int = 20):
    return database.recent_predictions(min(max(limit, 1), 200))
