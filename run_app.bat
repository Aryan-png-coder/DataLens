@echo off
rem Starts DataLens in your browser. Double-click this file.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Setting up DataLens for the first time...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
)
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof

:error
echo.
echo Setup failed. Make sure Python 3.10 or newer is installed and try again.
pause
