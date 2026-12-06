@echo off
REM ==============================================================================
REM Pneumothorax AI & RL Diagnostic Portal - Windows Stop Script
REM ==============================================================================

echo Stopping Pneumothorax diagnostic web server...
taskkill /F /IM python.exe /FI "WINDOWTITLE eq *website\app.py*" >nul 2>&1
echo Done.
