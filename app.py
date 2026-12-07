from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Network Traffic Classifier")
model = joblib.load(Path(__file__).resolve().with_name("model.joblib"))


class ConnectionInput(BaseModel):
    connection_duration_sec: float = Field(ge=0)
    bytes_transferred: float = Field(ge=0)
    packet_count: int = Field(ge=0)
    failed_login_attempts: int = Field(ge=0)
    service_port: str
    protocol: str
    source_reputation_score: float = Field(ge=0, le=100)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: ConnectionInput):
    df = pd.DataFrame([data.model_dump()])
    pred = model.predict(df)[0]
    return {"traffic_label": str(pred)}
