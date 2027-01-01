from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
import pytest
import json

from src.app import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_CSV_PATH = BASE_DIR / "data" / "test.csv"
LOG_FILE_PATH = Path(__file__).resolve().parent / "test_results.json"
FEATURE_COLS = ["Account_Age_Days", "Daily_Usage_Mins", "Login_Frequency"]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_from_test_csv(client):
    assert TEST_CSV_PATH.exists(), f"Missing {TEST_CSV_PATH}"
    df = pd.read_csv(TEST_CSV_PATH)

    analyzer = {
        "total": 0,
        "correct": 0,
        "total_churn": 0,
        "correct_churn": 0,
        "total_non_churn": 0,
        "correct_non_churn":0
    }



    # Test a sample of rows from data/test.csv
    for _, row in df[FEATURE_COLS + ["Churn"]].iterrows():
        payload = {
            "Account_Age_Days": int(row["Account_Age_Days"]),
            "Daily_Usage_Mins": int(row["Daily_Usage_Mins"]),
            "Login_Frequency": str(row["Login_Frequency"]),
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["churn_prediction"] in (0, 1)
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert isinstance(data["will_churn"], bool)
        assert data["risk_level"] in ("low", "medium", "high")

        analyzer["total"]+=1
        analyzer["correct"] += int(row["Churn"]) == int(data["churn_prediction"])
        if int(row["Churn"]):
            analyzer["total_churn"]+=1
            analyzer["correct_churn"] += int(row["Churn"]) == int(data["churn_prediction"])
        else:
            analyzer["total_non_churn"]+=1
            analyzer["correct_non_churn"] += int(row["Churn"]) == int(data["churn_prediction"])


    analyzer = json.dumps(analyzer, indent=2)
    print(analyzer)
    history = []
    if LOG_FILE_PATH.exists():
        history = json.loads(LOG_FILE_PATH.read_text())
    history.append(analyzer)
    LOG_FILE_PATH.write_text(json.dumps(history, indent=2))
