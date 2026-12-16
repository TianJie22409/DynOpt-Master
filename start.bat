@echo off
setlocal
cd /d "%~dp0"

set "PY_BIN=D:\anaconda3\envs\MyPytorch\python.exe"
if not exist "%PY_BIN%" (
    set "PY_BIN=python"
)

echo ========================================================
echo   DynOpt-Master Scientific Web Workbench
echo   Web UI           : http://127.0.0.1:8002
echo   Cherry Studio API: http://127.0.0.1:8002/v1
echo   Stop             : Press Ctrl+C
echo ========================================================
echo.

"%PY_BIN%" -m uvicorn app.main:app --host 127.0.0.1 --port 8002
endlocal
