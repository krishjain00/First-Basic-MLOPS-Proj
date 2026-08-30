from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

MODEL_PATH = Path("models/model.pkl")


def train():
    # Load dataset
    data = pd.read_csv("data/iris.csv")
    X = data.drop("target",axis=1)
    y = data["target"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    
    mlflow.set_experiment("iris-classification")
    
    with mlflow.start_run():
        n_estimators = 100
        max_depth = 20

        # Model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )

        # Train
        model.fit(X_train, y_train)

        # Evaluate
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        print(f"Accuracy: {accuracy:.4f}")
        
        #Log Parameters
        mlflow.log_param("n_estimators",n_estimators)
        mlflow.log_param("max_depth",max_depth)
        
        # Log metric
        mlflow.log_metric("accuracy",accuracy)

        # Save model
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        
        # Log model to MLflow
        mlflow.sklearn.log_model(model,name = "model")

        print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()