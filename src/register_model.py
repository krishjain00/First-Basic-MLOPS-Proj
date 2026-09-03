import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Get the iris-classification experiment
experiment = mlflow.get_experiment_by_name("iris-classification")

if experiment is None:
    raise ValueError("Experiment 'iris-classification' not found.")

# Find the latest run
runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["attributes.start_time DESC"],
    max_results=1,
)

if runs.empty:
    raise ValueError("No runs found.")

run_id = runs.iloc[0]["run_id"]

print(f"Latest run ID: {run_id}")

# Register the logged model from this run
model_uri = f"runs:/{run_id}/model"

result = mlflow.register_model(
    model_uri=model_uri,
    name="iris-classifier",
)

print(f"Model registered successfully.")
print(f"Model version: {result.version}")