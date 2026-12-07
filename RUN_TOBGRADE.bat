@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo First create your environment as described in README.md
    echo and run pip install -r requirements.txt
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
