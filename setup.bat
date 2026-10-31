@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Film Dust Cleaner - CPU setup
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo Python not found. Install Python 3.10-3.13 and enable "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

echo Installing base dependencies ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo Installing CPU PyTorch for LaMa (optional but recommended) ...
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo.
    echo PyTorch install failed. The app will still work with the NS engine.
    echo You can retry later:
    echo   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
)

echo.
echo Optional LaMa weights:
echo   .venv\Scripts\python download_lama.py
echo.
echo Done. Start with run_dust.bat
pause
exit /b 0

:fail
echo.
echo Setup failed. Check the network and Python version.
pause
exit /b 1
