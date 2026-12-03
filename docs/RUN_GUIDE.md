# Windows Run Guide (`RUN_GUIDE.md`)

All commands below work in standard **Windows Command Prompt (`cmd`)** or PowerShell from the repository root.

## 1. Fresh Environment Setup
```cmd
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt
```

## 2. Run the Full ML Pipeline
Rebuilds EDA, data quality audit, statistical tests, feature ablation, Optuna tuning, 5x3 CV comparison, calibration, evaluation CIs/simulations, SHAP/LIME/counterfactual artifacts, and logs the run to MLflow (`mlflow.db`, registered model `PurchaseIntentModel`) and `reports\experiment_runs.jsonl`:
```cmd
python run_pipeline.py
```

## 3. Regenerate Docs & Verify Consistency
```cmd
python scripts\generate_docs.py
python scripts\check_numbers.py
```

## 4. Run Tests & Linter
```cmd
python -m pytest -q tests
python -m ruff check src api dashboard tests run_pipeline.py
python -m black --check src api dashboard tests run_pipeline.py
```

### View MLflow runs
```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open http://127.0.0.1:5000 (experiment `purchase-intent-xai`, model registry tab shows `PurchaseIntentModel`).
Or run pipeline + tests + lint in a single command:
```cmd
scripts\run_all.bat
```

## 5. Launch the Interactive Dashboard
```cmd
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser.

## 6. Launch the FastAPI Service
```cmd
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Interactive Swagger docs are available at `http://localhost:8000/docs`.

## 7. Execute the Walkthrough Notebook
```cmd
python -m ipykernel install --user --name ecommerce-venv
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ecommerce-venv notebooks/01_walkthrough.ipynb
```

## 8. Docker Deployment (requires Docker Desktop)
```cmd
docker compose up --build
```
- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

## 9. Build the Submission Zip
Creates `purchase-intent-xai-submission.zip` in the project folder - code, data, trained models, reports, notebook
and docs, without `venv\`, `.git\`, caches or the local MLflow store:
```cmd
python scripts\make_submission_zip.py
```
