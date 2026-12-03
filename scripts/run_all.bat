@echo off
setlocal
echo === 1. Running end-to-end ML pipeline ===
python run_pipeline.py
if errorlevel 1 exit /b 1

echo === 2. Regenerating and checking documentation numbers ===
python scripts\generate_docs.py
if errorlevel 1 exit /b 1
python scripts\check_numbers.py
if errorlevel 1 exit /b 1

echo === 3. Running pytest test suite ===
python -m pytest -q tests
if errorlevel 1 exit /b 1

echo === 4. Running ruff lint + black format check ===
python -m ruff check src api dashboard tests run_pipeline.py
if errorlevel 1 exit /b 1
python -m black --check src api dashboard tests run_pipeline.py
if errorlevel 1 exit /b 1

echo === Pipeline, tests, and lint succeeded ===
echo Start API:       uvicorn api.main:app --host 0.0.0.0 --port 8000
echo Start Dashboard: streamlit run dashboard/app.py
echo MLflow UI:       mlflow ui --backend-store-uri sqlite:///mlflow.db
endlocal
