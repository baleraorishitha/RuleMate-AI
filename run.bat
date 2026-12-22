@echo off
rem Double-click to start RuleMate AI.
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\rulemate-ai\Scripts\python.exe"
if not exist "%PY%" (
  echo First run: creating the Python environment. This takes a few minutes.
  python -m venv "%USERPROFILE%\.venvs\rulemate-ai"
  "%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  "%PY%" -m pip install -r requirements.txt
)
"%PY%" ingest.py
"%PY%" -m streamlit run app.py
pause
