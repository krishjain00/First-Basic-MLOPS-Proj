# First-Basic-MLOPS-Proj

A beginner-friendly MLOps project that demonstrates how **Git/GitHub, DVC, MLflow, Docker, FastAPI, and Linux/Bash** can work together in a simple machine-learning workflow.

The ML problem is intentionally simple: **Iris classification using Random Forest**.

The goal of this project is **not** to build the best ML model. The goal is to understand the basic MLOps lifecycle:

```text
Data
 ↓
DVC
 ↓
Training
 ↓
MLflow
 ↓
Model
 ↓
Docker
 ↓
FastAPI
 ↓
Prediction
```

---

# 1. What this project teaches

## Git / GitHub

Used for:

- Version controlling source code
- Version controlling project configuration
- Keeping the project history
- Sharing the project remotely on GitHub

Think:

```text
Git → "Which version of my CODE am I using?"
```

---

## DVC

Used for:

- Dataset versioning
- ML pipeline definition
- Tracking model artifacts
- Reproducing the training pipeline
- Remote storage for datasets/artifacts

Think:

```text
DVC → "Which version of my DATA / PIPELINE / MODEL did I use?"
```

Important DVC commands:

```bash
dvc add data/iris.csv
dvc push
dvc pull
dvc repro
```

Meaning:

```text
dvc add
→ Start tracking a dataset/artifact

dvc push
→ Send tracked data to DVC remote storage

dvc pull
→ Retrieve tracked data from DVC remote storage

dvc repro
→ Reproduce the DVC pipeline
```

---

## MLflow

Used for experiment tracking.

It records:

- Parameters
- Metrics
- Experiment runs
- Model artifacts

Think:

```text
MLflow → "What experiment did I run and what result did I get?"
```

For example:

```text
Run 1
n_estimators = 100
max_depth = 5
accuracy = 0.9333

Run 2
n_estimators = 200
max_depth = 10
accuracy = ...
```

Each training execution can create a new MLflow run.

---

## Docker

Used to package and run the model-serving application in a consistent environment.

Think:

```text
Docker → "How do I package and run my application consistently?"
```

The Docker image contains:

```text
Linux environment
Python
Dependencies
FastAPI
Uvicorn
Application
Trained model
```

---

## FastAPI

Used to expose the trained model as an HTTP API.

The API provides:

```text
GET  /
POST /predict
```

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

---

## Linux / Bash

Used for:

- Bash commands
- File permissions
- Shell scripting
- Pipeline automation

The project contains:

```text
run_pipeline.sh
```

which automates:

```text
DVC pipeline
     ↓
Docker image build
```

---

# 2. Overall architecture

```text
                         GitHub
                            │
                            │
                    Code + Configuration
                            │
                            ▼
                  ┌───────────────────┐
                  │  Git Repository   │
                  └─────────┬─────────┘
                            │
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           ▼
             DVC                        MLflow
              │                           │
       Dataset + Pipeline          Experiments
       + Model tracking            Parameters
              │                     Metrics
              │                           │
              ▼                           │
         iris.csv                         │
              │                           │
              ▼                           │
          train.py ───────────────────────┘
              │
              ▼
          model.pkl
              │
              ▼
           Docker
              │
              ▼
       FastAPI Container
              │
              ▼
        /predict endpoint
              │
              ▼
          Prediction
```

---

# 3. Project structure

Final project structure:

```text
First-Basic-MLOPS-Proj/
│
├── app/
│   └── app.py
│
├── data/
│   ├── iris.csv
│   ├── iris.csv.dvc
│   └── .gitignore
│
├── models/
│   └── model.pkl
│
├── src/
│   └── train.py
│
├── .dvc/
│   ├── config
│   └── .gitignore
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── dvc.yaml
├── dvc.lock
├── requirements.txt
├── run_pipeline.sh
└── mlflow.db
```

Some files/directories are intentionally **not committed to Git**.

For example:

```text
models/
mlflow.db
mlruns/
```

are ignored because they are local/generated artifacts.

---

# 4. Machine learning workflow

The model uses the Iris dataset.

Training flow:

```text
data/iris.csv
      ↓
   train.py
      ↓
Train/Test Split
      ↓
RandomForestClassifier
      ↓
Evaluation
      ↓
model.pkl
```

The model is serialized using `joblib`.

---

# 5. What is serialization?

Serialization means converting an in-memory Python object into a form that can be stored and loaded later.

For example:

```python
joblib.dump(model, "models/model.pkl")
```

means:

```text
Trained Python model
        ↓
     serialize
        ↓
   model.pkl
```

Later:

```python
model = joblib.load("models/model.pkl")
```

means:

```text
model.pkl
    ↓
deserialize
    ↓
Python model object
```

So:

```text
serialize
→ Object → File

deserialize
→ File → Object
```

---

# 6. Why `Path` is used

The training script uses:

```python
from pathlib import Path

MODEL_PATH = Path("models/model.pkl")
```

`Path` is Python's convenient way of working with filesystem paths.

For example:

```python
MODEL_PATH.parent
```

returns:

```text
models/
```

and:

```python
MODEL_PATH.exists()
```

checks whether the file exists.

The model directory is created with:

```python
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
```

Then the model is saved with:

```python
joblib.dump(model, MODEL_PATH)
```

---

# 7. MLflow workflow

MLflow is integrated directly into `src/train.py`.

The training process uses:

```python
mlflow.set_experiment("iris-classification")
```

and:

```python
with mlflow.start_run():
```

Parameters are logged with:

```python
mlflow.log_param("n_estimators", n_estimators)
mlflow.log_param("max_depth", max_depth)
```

Metrics are logged with:

```python
mlflow.log_metric("accuracy", accuracy)
```

The trained model is logged with:

```python
mlflow.sklearn.log_model(model, name="model")
```

---

# 8. MLflow parameters vs metrics

This distinction is important.

## Parameter

A setting chosen for training.

Examples:

```text
n_estimators
max_depth
learning_rate
batch_size
```

Question:

```text
"What settings did I use?"
```

## Metric

A result produced by the model.

Examples:

```text
accuracy
precision
recall
F1
RMSE
MAE
```

Question:

```text
"How well did the model perform?"
```

---

# 9. Running MLflow

The project uses a local MLflow tracking database.

Start the MLflow UI with:

```powershell
mlflow ui
```

Then open:

```text
http://127.0.0.1:5000
```

The exact storage format may depend on the installed MLflow version.

In this project, the current setup uses:

```text
mlflow.db
```

Older MLflow tutorials may show:

```text
mlruns/
```

Do not assume that older tutorials match the current MLflow version.

---

# 10. DVC dataset versioning

The dataset is tracked using:

```bash
dvc add data/iris.csv
```

This creates:

```text
data/iris.csv.dvc
```

The actual dataset is not tracked directly by Git.

Conceptually:

```text
Git
 │
 └── data/iris.csv.dvc
          │
          │ dataset fingerprint/hash
          ▼
        DVC
          │
          └── actual dataset
```

The `.dvc` file contains metadata describing the particular dataset version.

---

# 11. Why not track the dataset directly with Git?

Git can store data files, but ML datasets can become large and can change frequently.

DVC separates:

```text
Git
→ code + metadata

DVC
→ actual ML data/artifacts
```

This allows Git and DVC to work together.

---

# 12. DVC remote

A DVC remote is the storage location where DVC keeps the actual tracked data.

For this learning project, the remote is a local folder outside the repository:

```text
M:\study\dvc-storage
```

The project is:

```text
M:\study\
│
├── First-Basic-MLOPS-Proj\
│
└── dvc-storage\
```

The remote was configured using:

```powershell
dvc remote add -d localstorage ..\dvc-storage
```

Then the dataset was uploaded with:

```powershell
dvc push
```

---

# 13. Why do we need a DVC remote?

Without a remote:

```text
GitHub
  └── iris.csv.dvc

Your computer
  └── actual dataset
```

If the local DVC cache is lost, the actual dataset may also be lost.

With a remote:

```text
GitHub
  └── iris.csv.dvc

DVC Remote
  └── actual dataset
```

The dataset can be restored with:

```powershell
dvc pull
```

In a real project, the remote could be:

```text
AWS S3
Google Cloud Storage
Azure Blob Storage
```

Our local folder is only for learning.

---

# 14. DVC pipeline

The project has:

```text
dvc.yaml
```

which defines the pipeline.

Conceptually:

```text
src/train.py ─────┐
                  │
data/iris.csv ────┼──→ train ──→ models/model.pkl
                  │
                  ┘
```

The stage is run using:

```powershell
dvc repro
```

DVC checks the dependencies.

If nothing changed:

```text
train stage skipped
```

If `train.py` changed:

```text
train.py changed
      ↓
train stage runs
      ↓
new model.pkl
```

If `iris.csv` changed:

```text
iris.csv changed
      ↓
train stage runs
      ↓
new model.pkl
```

---

# 15. `dvc.yaml` vs `dvc.lock`

This is an important distinction.

```text
dvc.yaml
→ Pipeline recipe/definition

dvc.lock
→ Exact recorded state of the pipeline
```

Think:

```text
dvc.yaml
"What should happen?"

dvc.lock
"What exact state was used?"
```

Both should be committed to Git.

---

# 16. Docker

The Dockerfile packages the prediction API.

Basic flow:

```text
Dockerfile
    ↓
docker build
    ↓
Docker Image
    ↓
docker run
    ↓
Container
```

The image contains:

```text
Python
Dependencies
FastAPI
Uvicorn
app.py
model.pkl
```

---

# 17. Dockerfile

The current Dockerfile is conceptually:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY models/ models/

EXPOSE 8000

CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

# 18. Understanding the Docker CMD

```dockerfile
CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

is equivalent to:

```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000
```

### `uvicorn`

The web server that runs the FastAPI application.

### `app.app:app`

Means:

```text
app/
└── app.py
      └── app = FastAPI(...)
```

So:

```text
app.app
→ Python module

:app
→ FastAPI object
```

### `--host 0.0.0.0`

Listen on all network interfaces inside the container.

This is important for Docker networking.

### `--port 8000`

Run the API server on port 8000.

---

# 19. Docker image vs container

This distinction is important.

```text
Dockerfile
    ↓
Image
    ↓
Container
```

## Image

A packaged blueprint containing the application and environment.

Example:

```text
iris-ml-api
```

## Container

A running instance of an image.

Example:

```powershell
docker run -p 8000:8000 iris-ml-api
```

---

# 20. Why Docker?

Without Docker:

```text
Python
    ↓
Install dependencies manually
    ↓
Configure environment
    ↓
Run application
```

Different machines may have:

```text
different Python versions
different package versions
different environments
```

With Docker:

```text
Docker image
    ↓
same packaged environment
    ↓
different machines/servers
```

Docker therefore helps with:

- Environment consistency
- Dependency isolation
- Reproducible application runtime
- Easier deployment
- Avoiding "works on my machine" problems

Docker does **not** replace Git, DVC, or MLflow.

Each tool has a different responsibility.

---

# 21. FastAPI prediction API

The API loads the trained model:

```python
model = joblib.load(MODEL_PATH)
```

The prediction endpoint is:

```text
POST /predict
```

Input example:

```json
{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}
```

The API passes the features to:

```python
model.predict(features)
```

and returns the prediction.

Interactive documentation:

```text
http://localhost:8000/docs
```

---

# 22. Docker networking

The container runs Uvicorn on:

```text
0.0.0.0:8000
```

The container is started with:

```powershell
docker run -p 8000:8000 iris-ml-api
```

This means:

```text
Your computer
localhost:8000
       │
       │ port mapping
       ▼
Container
0.0.0.0:8000
       │
       ▼
Uvicorn
       │
       ▼
FastAPI
```

The first `8000` is the host port.

The second `8000` is the container port.

---

# 23. `.dockerignore`

The project uses `.dockerignore` so unnecessary files aren't sent as Docker build context.

Important exclusions include:

```text
.git/
.dvc/
data/
src/
mlruns/
mlflow.db
__pycache__/
```

The model is intentionally not excluded because the serving container needs:

```text
models/model.pkl
```

---

# 24. Bash automation

The project contains:

```text
run_pipeline.sh
```

Its job is to automate:

```text
DVC pipeline
     ↓
Docker image build
```

The script uses:

```bash
set -e
```

which means:

> Stop immediately if a command fails.

The workflow is:

```text
./run_pipeline.sh
       ↓
dvc repro
       ↓
model updated if necessary
       ↓
docker build
       ↓
Docker image
```

---

# 25. Why DVC and Docker work together

Suppose the model hasn't changed:

```text
dvc repro
     ↓
training skipped
     ↓
existing model remains
```

Then Docker build can use cached layers.

If the model changes:

```text
dvc repro
     ↓
training runs
     ↓
new model.pkl
     ↓
docker build
     ↓
Docker detects changed model layer
     ↓
new image content
```

Important:

**Docker build still runs every time the script runs, but Docker can reuse cached layers when nothing relevant changed.**

---

# 26. Complete workflow

The complete project can be understood as:

```text
                    GitHub
                       │
                 Code version
                       │
                       ▼
                    Git
                       │
                       │
Dataset ───────────── DVC
  │                    │
  │              version + pipeline
  │                    │
  └──────────→ train.py
                   │
                   ▼
               model.pkl
                   │
                   ├──────────────→ MLflow
                   │                 │
                   │                 ├── Parameters
                   │                 ├── Metrics
                   │                 ├── Runs
                   │                 └── Model
                   │
                   ▼
                Docker
                   │
                   ▼
             FastAPI Container
                   │
                   ▼
              /predict
                   │
                   ▼
               Prediction
```

---

# 27. The simplest mental model

If you forget everything else, remember these five questions:

```text
Git
→ Which CODE?

DVC
→ Which DATA / PIPELINE / MODEL VERSION?

MLflow
→ Which EXPERIMENT / PARAMETERS / METRICS?

Docker
→ How do I PACKAGE AND RUN the application?

Bash
→ How do I AUTOMATE the workflow?
```

---

# 28. Common commands

## Git

```powershell
git status
git add <file>
git commit -m "message"
git push origin main
git pull
```

## DVC

```powershell
dvc add data/iris.csv
dvc push
dvc pull
dvc repro
dvc status
```

## MLflow

```powershell
mlflow ui
```

Then open:

```text
http://127.0.0.1:5000
```

## Docker

Build:

```powershell
docker build -t iris-ml-api .
```

List images:

```powershell
docker images
```

Run:

```powershell
docker run -p 8000:8000 iris-ml-api
```

List running containers:

```powershell
docker ps
```

Stop:

```powershell
docker stop <container_id>
```

Remove:

```powershell
docker rm <container_id>
```

## Bash

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

---

# 29. Reproducing the project later

If you forget everything and come back to this repository, the general process is:

```text
1. Clone GitHub repository
        ↓
2. Install Python dependencies
        ↓
3. Configure/access DVC remote
        ↓
4. dvc pull
        ↓
5. dvc repro
        ↓
6. docker build
        ↓
7. docker run
        ↓
8. Open /docs
```

Typical setup:

```powershell
git clone <repository>
cd First-Basic-MLOPS-Proj

pip install -r requirements.txt

dvc pull

dvc repro

docker build -t iris-ml-api .

docker run -p 8000:8000 iris-ml-api
```

Then:

```text
http://localhost:8000/docs
```

---

# 30. What this project does NOT cover

This is intentionally a **basic MLOps project**.

It does not deeply cover:

- Cloud deployment
- Kubernetes
- CI/CD
- Model monitoring
- Data drift
- Model drift
- Feature stores
- Production model registries
- Distributed training
- Cloud-based DVC storage
- Production ML serving infrastructure

Those are natural topics for future projects.

---

# 31. Final takeaway

This project demonstrates a basic but complete MLOps lifecycle:

```text
                DEVELOPMENT
                     │
                     ▼
                Git/GitHub
                     │
                     ▼
              Dataset + Code
                     │
                     ▼
                    DVC
                     │
                     ▼
                ML Pipeline
                     │
                     ▼
                  MLflow
                     │
              Experiments/Metrics
                     │
                     ▼
                Trained Model
                     │
                     ▼
                  Docker
                     │
                     ▼
                FastAPI API
                     │
                     ▼
                Predictions
```

The main lesson is not the Iris model.

The main lesson is **how different MLOps tools solve different problems and work together**.
