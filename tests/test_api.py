from fastapi.testclient import TestClient

from app.app import app

from sklearn.ensemble import RandomForestClassifier
import pandas as pd


client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Iris Classification API is Running."


def test_prediction(monkeypatch):
    test_data = pd.DataFrame([
        {
            "sepal length (cm)": 5.1,
            "sepal width (cm)": 3.5,
            "petal length (cm)": 1.4,
            "petal width (cm)": 0.2,
        },
        {
            "sepal length (cm)": 6.0,
            "sepal width (cm)": 3.0,
            "petal length (cm)": 4.8,
            "petal width (cm)": 1.8,
        },
    ])

    test_target = [0, 1]

    test_model = RandomForestClassifier(random_state=42)
    test_model.fit(test_data, test_target)

    monkeypatch.setattr(
        "app.app.load_model",
        lambda: test_model
    )

    response = client.post(
        "/predict",
        json={
            "sepal_length": 5.1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )

    assert response.status_code == 200
    assert "prediction" in response.json()