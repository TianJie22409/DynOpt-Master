@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo   DynOpt-Master Desktop App Builder (Electron + Windows)
echo ========================================================
echo.

echo [1/3] Building React frontend into static\dist ...
cd /d "%~dp0frontend"
call npm.cmd run build
if errorlevel 1 (
    echo [ERROR] Frontend build failed.
    exit /b 1
)

echo.
echo [2/3] Checking Electron desktop dependencies ...
cd /d "%~dp0desktop"
if not exist "node_modules\electron" (
    call npm.cmd install
    if errorlevel 1 (
        echo [ERROR] Electron npm install failed.
        exit /b 1
    )
)

echo.
echo [3/3] Packaging Windows executable (.exe) ...
call npm.cmd run build:exe
if errorlevel 1 (
    echo [ERROR] Electron packaging failed.
    exit /b 1
)

echo.
echo ========================================================
echo   Build Complete!
echo   Portable EXE : desktop\release\win-unpacked\DynOpt-Master.exe
echo   Installer    : desktop\release\DynOpt-Master-Setup-1.0.0.exe
echo ========================================================
endlocal
