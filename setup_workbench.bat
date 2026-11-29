@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 课声工作台首次配置
echo 请先安装 64 位 Python 3.12，首次配置需要联网。
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-web.txt
if errorlevel 1 goto failed
echo 配置完成，正在启动。以后可直接双击 start_workbench.bat。
".venv\Scripts\python.exe" scripts\launch_workbench.py
pause
exit /b 0
:failed
echo 配置未完成。请按 docs\环境与启动说明.txt 检查 Python 和网络。
pause
exit /b 1
