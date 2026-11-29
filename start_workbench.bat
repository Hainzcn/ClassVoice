@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" scripts\launch_workbench.py
) else (
  python scripts\launch_workbench.py
)
pause
