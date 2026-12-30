import os
import pytest
from fraud.data_gen import generate_transactions
from fraud.model import train

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    train(generate_transactions(n=12000, seed=9), artifacts_dir=str(artifacts))
    os.environ["ARTIFACTS_DIR"] = str(artifacts)
    os.environ["ONLINE_STORE"] = "memory"
    import importlib
    import fraud.api as api
    importlib.reload(api)
    from fastapi.testclient import TestClient
    return TestClient(api.app)

def test_health_and_score(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score", json={
        "transaction_id": "t1", "user_id": "user_0001",
        "timestamp": "2026-03-01T03:00:00", "amount": 999.0,
        "merchant_category": "crypto"})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_score"] <= 1.0
    assert body["decision"] in ("approve", "review")

def test_score_validation(client):
    r = client.post("/score", json={
        "transaction_id": "t2", "user_id": "user_0001",
        "timestamp": "2026-03-01T03:00:00", "amount": -5,
        "merchant_category": "grocery"})
    assert r.status_code == 422
