# System architecture

## Offline training pipeline

CSV ingestion and schema checks → EDA and outlier investigation → chronological/stratified split → train-only preprocessing → model comparison on validation → selected estimator and holdout metrics → serialized models.

- `machine_learning/01_eda.py`: data profiles, visualizations, checksums.
- `machine_learning/02_preprocess.py`: feature dictionaries, train/validation/test data and fitted preprocessing pipelines.
- `machine_learning/03_train_models.py`: train candidate models, select on validation metrics, save selected estimators and measured test results.

## Online inference

1. React form gathers expected crop and climate conditions.
2. Axios sends typed JSON through the Vite local development proxy.
3. FastAPI/Pydantic validates domain inputs and calls the model service.
4. The startup-loaded preprocessing pipeline constructs the expected feature representation.
5. The service selects the relevant general yield, coconut yield or crop recommendation model. It calculates a real result and includes warnings and reference data.
6. React renders the numerical estimate or class scores, historical charts and limitations.

Backend starts on 127.0.0.1:8000; Vite serves the frontend on localhost:5173. Neither training nor external LLM calls occur during inference.

## Design trade-offs

- Independent regression/classification: different inputs, targets and evaluation metrics.
- Coconut separated by heterogeneous source units; no comparisons across incompatible crop scales.
- Inference models and fitted preprocessors loaded once for lower latency.
- CORS settings and Vite proxy support local development; a public deployment would need authentication, rate limiting, hardened hosting, and monitoring.
- This release is stateless and local-only, with no login, SQL database, chatbot or external API dependencies.

## API contracts

See `/docs` in the running FastAPI application, or `backend/app/schemas/api.py`. Supported routes are documented in the main README.
