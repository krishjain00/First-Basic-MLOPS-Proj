from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

MODEL_PATH = Path("models/model.pkl")


def load_model():
    return joblib.load(MODEL_PATH)

app = FastAPI(title = "Iris Classification API")

class IrisInput(BaseModel):
    sepal_length : float
    sepal_width : float
    petal_length : float
    petal_width : float
    
@app.get("/")
def home():
    return {"message" : "Iris Classification API is Running."}

@app.post("/predict")
def predict(data : IrisInput):
    model = load_model()
    features = pd.DataFrame([{
        "sepal length (cm)": data.sepal_length,
        "sepal width (cm)": data.sepal_width,
        "petal length (cm)": data.petal_length,
        "petal width (cm)": data.petal_width,
    }])

    prediction = model.predict(features)
    return {"prediction" : int(prediction[0])}