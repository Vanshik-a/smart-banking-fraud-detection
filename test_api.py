import io
import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ["FRAUD_DB"] = os.path.join(os.path.dirname(__file__), "test_fraud.db")

import app as app_module          # noqa: E402
import database                   # noqa: E402
import predict                    # noqa: E402

client = TestClient(app_module.app)
VALID = {f: 0.0 for f in predict.FEATURES}
VALID["Amount"] = 149.62


@pytest.fixture(autouse=True)
def fresh_db():
    database.init_db()
    with database.get_conn() as c:       # clear tables instead of deleting the file
        c.execute("DELETE FROM predictions")
        c.execute("DELETE FROM uploads")
    yield


def csv_bytes(rows=1, drop=None, extra=None):
    cols = [c for c in predict.FEATURES if c != drop] + ([extra] if extra else [])
    line = ",".join("0" for _ in cols)
    return ("\n".join([",".join(cols)] + [line] * rows)).encode()


def post_csv(data, name="t.csv"):
    return client.post("/predict-csv", files={"file": (name, io.BytesIO(data), "text/csv")})


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_valid_prediction():
    r = client.post("/predict", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert body["prediction"] in ("FRAUD", "LEGITIMATE")
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold"] == predict.threshold


def test_missing_feature_rejected():
    bad = {k: v for k, v in VALID.items() if k != "V5"}
    assert client.post("/predict", json=bad).status_code == 422


def test_unexpected_field_rejected():
    assert client.post("/predict", json={**VALID, "hacker": 1}).status_code == 422


def test_invalid_data_type_rejected():
    assert client.post("/predict", json={**VALID, "Amount": "abc"}).status_code == 422


def test_prediction_saved_to_database():
    rid = client.post("/predict", json=VALID).json()["record_id"]
    rows = client.get("/transactions").json()
    assert any(r["id"] == rid for r in rows)


def test_csv_upload_valid():
    r = post_csv(csv_bytes(rows=3))
    assert r.status_code == 200 and r.json()["total_transactions"] == 3


def test_csv_empty_file_rejected():
    assert post_csv(b"").status_code == 400


def test_csv_missing_column_rejected():
    assert post_csv(csv_bytes(drop="V1")).status_code == 422


def test_csv_unexpected_column_rejected():
    assert post_csv(csv_bytes(extra="Hacker")).status_code == 422


def test_csv_wrong_extension_rejected():
    assert post_csv(csv_bytes(), name="data.txt").status_code == 400


def test_csv_oversized_rejected():
    assert post_csv(b"a" * (app_module.MAX_UPLOAD_BYTES + 1)).status_code == 413
