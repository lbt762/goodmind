@echo off
setlocal
cd /d "%~dp0\.."

.venv\Scripts\python.exe tests\test_workspace_graph.py
if errorlevel 1 exit /b %errorlevel%

.venv\Scripts\python.exe tests\test_fallback.py
if errorlevel 1 exit /b %errorlevel%

echo Script checks passed
