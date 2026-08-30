from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("models/model.pkl")
model = joblib.load(MODEL_PATH)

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
    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width,
    ]]
    
    prediction = model.predict(features)
    return {"prediction" : int(prediction[0])}