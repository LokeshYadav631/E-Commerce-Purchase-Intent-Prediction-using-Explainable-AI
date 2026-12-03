@echo off
REM One-time clean-up: removes caches, old training logs, the old zip and files that moved to docs\.
REM Does NOT touch venv\, .git\, your code, data, models or reports. Deletes itself when done.
cd /d "%~dp0"
echo Cleaning project folder: %cd%
for %%D in (catboost_info .pytest_cache .ruff_cache .ipynb_checkpoints notebooks\.ipynb_checkpoints) do (
    if exist "%%D" rd /s /q "%%D" && echo   removed %%D\
)
for /d /r %%D in (__pycache__) do (
    echo %%D | findstr /i /c:"\venv\" >nul || (if exist "%%D" rd /s /q "%%D")
)
echo   removed __pycache__ folders (outside venv)
for %%F in (purchase-intent-xai-v2.zip AUDIT.md VIVA_QA.md PRESENTATION_OUTLINE.md RUN_GUIDE.md) do (
    if exist "%%F" del /q "%%F" && echo   removed %%F  (now in docs\ where applicable)
)
for %%F in (02_segments.png 04_batch_monitoring.png 05_potential_buyers.png 06_performance_simulator.png 08_business_insights.png) do (
    if exist "docs\screenshots\%%F" del /q "docs\screenshots\%%F" && echo   removed old screenshot %%F
)
echo.
echo Done. Build the submission zip with:  python scripts\make_submission_zip.py
(goto) 2>nul & del "%~f0"
