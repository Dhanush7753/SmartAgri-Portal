# SmartAgri Portal

**End-to-end agricultural decision support with machine learning, deep learning, FastAPI and React.**

SmartAgri estimates recorded crop yield for a user-defined agricultural scenario, ranks compatible crops from soil and climate inputs, and explores historical crop data through a responsive dashboard. All predictions and performance metrics come from trained model artifacts and historical datasets—not frontend fixtures.

## Features

- **Yield prediction:** estimate recorded yield from crop, state, season, year, area and rainfall; inspect historical comparisons and extrapolation warnings.
- **Crop recommendation:** rank three of 22 learned crop categories using seven soil and climate features; examine observed training-condition ranges.
- **Agricultural analytics:** filter historical data by crop, state and season; compare recorded yield, production and coverage.
- **Model evaluation:** compare held-out metrics for the trained regression and classification models.
- **Reproducible workflow:** data profiling, leakage-aware preprocessing, validation-based model selection, serialized estimators, typed REST endpoints and API tests.

## Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, Axios, Recharts, Tailwind CSS, Lucide |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| ML / DL | Scikit-learn, TensorFlow / Keras, Pandas, NumPy, Joblib |
| Evaluation | Matplotlib, Seaborn, held-out metrics, unittest |
| Development | VS Code, Git, GitHub |

## Architecture

```mermaid
flowchart TD
    D[Historical agricultural CSVs] --> P[EDA and train-only preprocessing]
    P --> T[Train and validate candidate models]
    T --> A[Persist fitted preprocessors and selected models]
    T --> E[Evaluation reports and metrics]
    UI[React forms, dashboard, analytics] <-->|JSON REST API| API[FastAPI and Pydantic]
    API --> I[Prediction service]
    A --> I
    D --> I
    E --> I
    I --> API
```

Training and inference are separate. FastAPI loads the persisted artifacts once at startup and applies exactly the saved preprocessing to new inputs.

## Datasets and methodology

| Dataset | Observed coverage | Target |
|---|---|---|
| Crop Yield ([Mendeley V2](https://doi.org/10.17632/ncw2vbcgnk.2)) | 19,689 records, 55 crops, 30 states/territories, 1997–2020 | Recorded numerical yield |
| Crop Recommendation ([Mendeley V1](https://doi.org/10.17632/2mht7hz98y.1)) | 2,200 records, 22 crop labels | Crop class |

- Regression uses chronological train (1997–2015), validation (2016–2017) and test (2018–2020) splits.
- Classification uses stratified 70/15/15 splits.
- Preprocessing fits median/mode imputation, one-hot encoding, standardization and the area log transformation only on training data.
- Production is excluded as a leakage-prone post-harvest feature. Fertilizer and pesticide totals are excluded because reliable pre-harvest values and comparable rates are not established.
- IQR analysis identifies potentially unusual values. Valid rare or extreme agricultural observations are **not** globally removed.
- Coconut yield is modeled separately because its numerical target scale differs drastically from other crop records.
- Models compared include linear and ridge regression, Random Forest, Gradient Boosting and multiple Keras neural networks; five classical classifiers are compared for recommendation. Selection uses validation metrics, not test scores.

See [dataset details](docs/datasets.md) and [the architecture](docs/architecture.md).

## Evaluation results

[Measured model results](docs/model-results.md) are generated from the actual saved metadata by `scripts/prepare_release.py`. They include selected models, held-out metrics, split counts and evaluation coverage.

Metrics can differ across reruns and platforms. R² is explained variance, not percentage accuracy. Classification accuracy on the restricted held-out dataset does not establish real-world agronomic success.

## Getting started

### Prerequisites

- Python 3.11 (64-bit recommended; use the package versions captured in the repository)
- Node.js compatible with Vite 7 (at least 22.12)
- Git and an internet connection for package installation and dataset download

### 1. Clone

```bash
git clone https://github.com/Dhanush7753/SmartAgri-Portal.git
cd SmartAgri-Portal
```

Replace the URL if the repository was published under a different account or name.

### 2. Create the Python environment (Windows CMD)

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements-reproducible.txt
```

On macOS/Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`. Package availability varies by architecture; train locally with compatible versions rather than reusing artifacts from a different environment.

### 3. Download the original datasets

Visit the two Mendeley links above and place the original files into the project:

```text
data/raw/
├── crop_yield.csv
└── Crop_Recommendation.csv
```

The source data and trained artifacts are intentionally not committed. See [data setup and checksums](docs/datasets.md).

### 4. Prepare and train models

Run from the project root with the virtual environment active:

```cmd
python machine_learning/01_eda.py
python machine_learning/02_preprocess.py
python machine_learning/03_train_models.py
```

The default training includes neural networks; runtime depends on hardware. Only train once unless data, dependencies or training configuration change.

### 5. Start the backend

```cmd
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: http://127.0.0.1:8000/docs

### 6. Start the frontend in a second terminal

From the project root:

```cmd
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. Keep both servers running. On Windows you can subsequently double-click `start_backend.cmd` and `start_frontend.cmd` to start them without retraining.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Inference readiness and loaded models |
| GET | /api/crops | Supported crop categories |
| GET | /api/locations | State, season, year and training metadata |
| POST | /api/predict-yield | Scenario yield estimation |
| POST | /api/recommend-crop | Top-three crop scores |
| GET | /api/analytics | Filtered historical data |
| GET | /api/model-performance | Actual held-out performance |

Example recommendation body:

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 25,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 200
}
```

These are example dataset-scale inputs, not fertilizer prescriptions.

## Testing

With trained artifacts and both CSV files available, activate the environment and run from `backend`:

```cmd
python -m unittest discover -s tests -p test_api.py -v
```

In `frontend`:

```cmd
npm run build
```

See [functional testing checklist](docs/testing.md) for browser verification.

## Project layout

```text
SmartAgri-Portal/
├── backend/
│   ├── app/          # API routes, schemas and inference services
│   ├── models/       # Generated locally
│   └── tests/
├── data/             # Source/processed datasets kept locally
├── frontend/         # React and Vite
├── machine_learning/ # EDA, preprocessing, training
├── reports/          # Generated locally
├── docs/
├── scripts/
└── requirements-reproducible.txt
```

## Limitations

This is a portfolio decision-support project, not a production agricultural advisory or guaranteed harvest forecast. Historical data ends in 2020; future years extrapolate. Yield is reported in crop-specific recorded source units whose physical meaning is not independently verified. Recommendation scores are model preferences, not calibrated farm-success probabilities. No live weather, chemical application recommendations, user accounts, chatbot, cloud deployment or real-time field measurements are included in this release.

## Attribution

Dataset sources: the linked Mendeley Data records above. Dashboard image attribution is recorded in [frontend/IMAGE_CREDITS.md](frontend/IMAGE_CREDITS.md). Source datasets, model artifacts and generated row-level reports remain local; consult the original sources for their terms and citations.

Developed by **Dhanush B M**.
