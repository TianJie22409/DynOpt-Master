@echo off
setlocal
cd /d "%~dp0"

set "PY_BIN=D:\anaconda3\envs\MyPytorch\python.exe"
if not exist "%PY_BIN%" (
    set "PY_BIN=python"
)

echo ========================================================
echo   DynOpt-Master Zero-Token Full Test Suite (pytest)
echo ========================================================
echo.

"%PY_BIN%" -m pytest -v
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
    echo [PASS] All DynOpt-Master automated tests passed.
) else (
    echo [FAIL] Test suite exited with code %EXIT_CODE%.
)
exit /b %EXIT_CODE%
