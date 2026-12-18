@echo off
chcp 65001 >nul
cd /d "%~dp0"
"%LOCALAPPDATA%\FootballMotion\venv\Scripts\python.exe" run_app.py
pause
