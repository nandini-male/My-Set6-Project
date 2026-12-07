# Network Traffic Classification Using MLOps

Set 6 project for classifying network connections as `normal` or `suspicious`. The workflow covers exploratory data analysis, preprocessing, two classification models, MLflow tracking, Prefect orchestration, automated checks, and a FastAPI prediction service.

## Student and Repository Details

| Field | Value |
| --- | --- |
| Student name | Not provided |
| Roll number | Not provided |
| Registration number | Not provided (if required) |
| University | Vignan's Foundation for Science, Technology & Research (VFSTR) |
| Branch | Computer Science and Engineering (CSE) |
| Set number | 6 |
| Project title | Network Traffic Classification Using MLOps |
| GitHub username | Not provided |
| GitHub repository | Not provided |
| Email | Not provided |

Replace the `Not provided` values before submitting or publishing. No student identity, email, username, or repository URL was present in the supplied project files, so none has been inferred.

## Technologies

- Python 3.12 (the CI runtime)
- pandas, scikit-learn, matplotlib, and joblib
- MLflow for experiments, parameters, metrics, and fitted-model artifacts
- Prefect for local pipeline orchestration
- FastAPI, Pydantic, and Uvicorn for inference
- pytest and flake8 for tests and code validation
- GitHub Actions for CI
- Docker for containerized API deployment

## Project Structure

```text
.
|-- .github/workflows/ci.yml   # CI checks on pushes and pull requests
|-- tests/test_pipeline.py     # preprocessing, model, and API checks
|-- app.py                     # FastAPI prediction service
|-- dashboard.py               # optional MLflow and plot dashboard
|-- eda_and_train.py           # EDA, model training, evaluation, and tracking
|-- pipeline.py                # Prefect flow and tasks
|-- set6_network_traffic.csv   # project dataset
|-- model.joblib               # fitted pipeline used by the API
|-- Dockerfile                 # API image definition
|-- requirements.txt           # Python dependencies
`-- README.md
```

Training writes `model.joblib`, `class_distribution.png`, `feature_relationship.png`, and `confusion_matrix.png` in the project directory. MLflow data is written to the local `mlruns/` directory.

## Setup

Use Python 3.12 to match the CI workflow. From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate` after creating the environment with `python3.12 -m venv .venv`.

## Train and Evaluate

Run exploratory analysis, fit Logistic Regression and Random Forest pipelines, evaluate them on the held-out split, log each run to MLflow, and save the best pipeline:

```powershell
python eda_and_train.py
```

The script prints accuracy, weighted precision, weighted recall, weighted F1, and the selected model. It also writes plots and `model.joblib` as listed above.

### MLflow

In a second terminal, from the project directory, view the recorded experiment:

```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The experiment is named `network_traffic_classification`; each model run records its model parameters, evaluation metrics, and fitted scikit-learn pipeline artifact.

## Prefect Pipeline

Run the orchestrated load, preprocessing, training, evaluation, MLflow logging, and model-selection flow locally:

```powershell
python pipeline.py
```

The pipeline uses Prefect's local flow/task execution; a separate Prefect server is not required.

## Tests and CI

Run checks locally:

```powershell
flake8 . --exclude=.venv,venv,__pycache__,mlruns --max-line-length=120
python -m pytest -v
```

GitHub Actions runs flake8 and pytest on pushes to `main`/`master` and on pull requests. The tests cover preprocessing and model fitting, a minimum model-performance threshold, missing feature values, default dataset path resolution, prediction behavior, and invalid API inputs.

## FastAPI Service

Start the API from the project directory:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

- `GET /health` reports service health.
- `POST /predict` validates a connection record and returns its `traffic_label`.
- `GET /docs` provides the interactive OpenAPI page.

Example request (the feature names and categorical values match the dataset):

```json
{
  "connection_duration_sec": 1.8,
  "bytes_transferred": 304,
  "packet_count": 39,
  "failed_login_attempts": 0,
  "service_port": "dns",
  "protocol": "tcp",
  "source_reputation_score": 21.8
}
```

Numeric counts and durations must be non-negative. `source_reputation_score` must be between 0 and 100. `service_port` is a string category in the supplied CSV.

The optional dashboard is started separately with `uvicorn dashboard:app --host 127.0.0.1 --port 8001`. It exposes `/`, `/api/runs`, `/plots/{name}`, and `/predict` and reads the local MLflow runs and generated plots.

## Docker

Build and run the API image:

```powershell
docker build -t network-traffic-api .
docker run --rm -p 8000:8000 --name network-traffic-api network-traffic-api
```

The API is then available at `http://localhost:8000`, with interactive docs at `/docs`. The image uses the checked-in `model.joblib`; rerun training before building if you want to package a newly selected model.

## Evaluation Results

No new evaluation scores are reported here because this workspace could not execute pandas: Windows Application Control blocked pandas' native `vectorized` extension during pytest collection. Docker CLI is installed, but its Linux engine was not running. Run `python eda_and_train.py` in a working Python environment and record the printed metrics here; the existing model artifact is not presented as newly verified evidence.
