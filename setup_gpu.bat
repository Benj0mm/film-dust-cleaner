@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "CUDA_TAG=%~1"
if "%CUDA_TAG%"=="" set "CUDA_TAG=cu128"
if /I "%CUDA_TAG%"=="cpu" (
    call setup.bat
    exit /b %errorlevel%
)

set "TORCH_INDEX="
if /I "%CUDA_TAG%"=="cu128" set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
if /I "%CUDA_TAG%"=="cu124" set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
if /I "%CUDA_TAG%"=="cu121" set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
if not defined TORCH_INDEX (
    echo Unknown CUDA tag: %CUDA_TAG%
    echo Use one of: cu128  cu124  cu121  cpu
    pause
    exit /b 1
)

echo ============================================================
echo  Film Dust Cleaner - GPU setup (%CUDA_TAG%)
echo  PyTorch CUDA download can be several GB.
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

echo Installing PyTorch from %TORCH_INDEX% ...
"%PY%" -m pip install torch --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

echo.
echo Verifying PyTorch / CUDA:
"%PY%" -c "import torch; print('torch', torch.__version__); print('CUDA', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA GPU')"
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
echo For a CPU-only install, run setup.bat
pause
exit /b 1
