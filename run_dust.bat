@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" film_dust.py %*
    goto :end
)

where python >nul 2>nul
if errorlevel 1 (
    echo Python not found. Run setup.bat first.
    pause
    exit /b 1
)

python film_dust.py %*
if errorlevel 1 (
    echo.
    echo If dependencies are missing, run setup.bat first.
    pause
)
:end
