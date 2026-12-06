@echo off
REM ==============================================================================
REM Pneumothorax AI & RL Diagnostic Portal - Windows Startup Script
REM ==============================================================================

cd /d "%~dp0"

echo ================================================================================
echo  Starting Pneumothorax AI Diagnostic Portal on Windows...
echo  Local URL: http://localhost:5001 or http://127.0.0.1:5001
echo ================================================================================

if exist "venv\Scripts\python.exe" (
    set PYTHON_EXEC=venv\Scripts\python.exe
) else (
    set PYTHON_EXEC=python
)

set PORT=5001
start /B %PYTHON_EXEC% website\app.py > website\app.log 2>&1
echo Web application running in background.
echo Check website\app.log for server logs.
