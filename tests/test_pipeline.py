import os
import sys

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import preprocess_data, train_model  # noqa: E402
from pipeline import load_data  # noqa: E402
from app import app  # noqa: E402

client = TestClient(app)


def get_test_df() -> pd.DataFrame:
    if os.path.exists("set6_network_traffic.csv"):
        return pd.read_csv("set6_network_traffic.csv").drop_duplicates()
    # Fallback synthetic dataset when CSV is not committed to CI
    rows = []
    for i in range(40):
        is_suspicious = i % 2 == 1
        rows.append({
            "connection_duration_sec": 50.0 + i if is_suspicious else 2.0 + (i % 5),
            "bytes_transferred": 50000 + i * 100 if is_suspicious else 500 + i * 10,
            "packet_count": 400 + i if is_suspicious else 10 + (i % 5),
            "failed_login_attempts": 5 + (i % 3) if is_suspicious else 0,
            "service_port": 22 if is_suspicious else 443,
            "protocol": "TCP" if is_suspicious else "HTTPS",
            "source_reputation_score": 0.1 if is_suspicious else 0.9,
            "traffic_label": "suspicious" if is_suspicious else "normal",
        })
    return pd.DataFrame(rows)


def test_preprocessing_and_training():
    df = get_test_df()
    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)
    assert len(X_train) > 0 and len(X_test) > 0

    pipe = train_model.fn(
        "RandomForest",
        RandomForestClassifier(n_estimators=50, random_state=42),
        preprocessor,
        X_train,
        y_train,
    )
    preds = pipe.predict(X_test)
    assert len(preds) == len(y_test)


def test_preprocessing_handles_missing_features():
    df = get_test_df()
    df.loc[df.index[0], "connection_duration_sec"] = None
    df.loc[df.index[1], "protocol"] = None

    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)
    pipe = train_model.fn(
        "RandomForest",
        RandomForestClassifier(n_estimators=20, random_state=42),
        preprocessor,
        X_train,
        y_train,
    )

    assert len(pipe.predict(X_test)) == len(y_test)


def test_default_dataset_path_is_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    df = load_data.fn()

    assert not df.empty
    assert "traffic_label" in df.columns


def test_prediction_api_and_input_validation():
    payload = {
        "connection_duration_sec": 1.8,
        "bytes_transferred": 304,
        "packet_count": 39,
        "failed_login_attempts": 0,
        "service_port": "dns",
        "protocol": "tcp",
        "source_reputation_score": 21.8,
    }

    assert client.get("/health").json() == {"status": "ok"}
    prediction = client.post("/predict", json=payload)
    assert prediction.status_code == 200
    assert prediction.json()["traffic_label"] in {"normal", "suspicious"}

    payload["packet_count"] = -1
    assert client.post("/predict", json=payload).status_code == 422

    payload["packet_count"] = 39
    payload["source_reputation_score"] = 101
    assert client.post("/predict", json=payload).status_code == 422


def test_model_performance_validation():
    df = get_test_df()
    preprocessor, X_train, X_test, y_train, y_test = preprocess_data.fn(df)
    pipe = train_model.fn(
        "RandomForest",
        RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced"),
        preprocessor,
        X_train,
        y_train,
    )
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    assert acc >= 0.70, f"Accuracy {acc:.2f} below threshold 0.70"
    assert f1 >= 0.70, f"F1-score {f1:.2f} below threshold 0.70"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
