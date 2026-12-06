@echo off
REM Windows Background Service Stop Script
echo Terminating Pneumothorax Web Application background process...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000') do taskkill /F /PID %%a >nul 2>&1
echo Background process stopped.
