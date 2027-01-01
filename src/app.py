from fastapi import FastAPI
from contextlib import asynccontextmanager
import joblib
from pydantic import BaseModel, Field
from enum import Enum
import pandas as pd
from typing import Literal
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
TRAIN_SCRIPT = BASE_DIR / "src" / "train.py"

model = None

@asynccontextmanager
async def life_span(app: FastAPI):
    global model
    if not MODEL_PATH.exists():
        print(f"Model not found at {MODEL_PATH}. Running training script...")
        subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT)],
            check=True,
            cwd=BASE_DIR,
        )
    model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    lifespan=life_span,
    title="Churn Prediction API", 
    description="Predict customer churn using machine learning models", 
    version="1.0.0"
)

class FrequencyEnum(str, Enum):
    Daily="Daily"
    Weekly="Weekly"
    Rarely="Rarely"

class EmployeeInput(BaseModel):
    Account_Age_Days: int = Field(..., ge=0)
    Daily_Usage_Mins: int = Field(..., ge=0, le=24*60)
    Login_Frequency: FrequencyEnum = Field(
        ...,
        title="Login Frequence",
        description="how often does the employee login, can take: Daily, Weekly, Rarely",
        examples=["Weekly"],
    )

class PredictionResponse(BaseModel):
    churn_prediction: int = Field(..., description="0 = stay, 1 = churn")
    churn_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of churning")
    will_churn: bool = Field(..., description="True if predicted to churn")
    risk_level: Literal["low", "medium", "high"] = Field(..., description="Risk bucket based on probability")


#a simple funcion to measure risk
def get_risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "high"
    if prob >= 0.4:
        return "medium"
    return "low"


@app.get("/health")
async def get_health():
    return {"status": "OK"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(employee: EmployeeInput)->PredictionResponse:
    row = pd.DataFrame([employee.model_dump()])
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])

    return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=probability,
            will_churn=bool(prediction),
            risk_level=get_risk_level(probability),
        )
    
