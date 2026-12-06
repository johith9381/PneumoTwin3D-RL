@echo off
REM Windows Background Service Launch Script for Pneumothorax Web Application
echo Starting Pneumothorax RL Diagnostic Portal as Background Service...
cd /d "%~dp0.."
start /B pythonw website/app.py > website/app.log 2>&1
echo Web application launched in background. Server running at http://127.0.0.1:5000
echo Logs available at website/app.log
