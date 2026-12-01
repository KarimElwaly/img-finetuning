@echo off
setlocal enabledelayedexpansion

echo =======================================================
echo Setting up Python Virtual Environment for YOLO Training
echo =======================================================

cd /d "%~dp0"

:: 1. Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH. Please install Python 3.10+ and add it to PATH.
    pause
    exit /b 1
)

:: 2. Create venv if not already present
if not exist "venv" (
    echo [1/4] Creating virtual environment 'venv'...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
) else (
    echo [1/4] Virtual environment 'venv' already exists.
)

:: 3. Activate venv
echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

:: 4. Upgrade pip
echo [3/4] Upgrading pip...
python -m pip install --upgrade pip

:: 5. Install PyTorch with CUDA support and dependencies
echo [4/4] Installing dependencies from requirements.txt...
echo (Installing PyTorch with CUDA 12.8 support for RTX 50-series Blackwell and modern GPUs...)
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

echo.
echo =======================================================
echo Checking PyTorch and CUDA installation...
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available : {torch.cuda.is_available()}'); print(f'Device Name    : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"
echo =======================================================
echo.
echo [DONE] Setup complete! To activate the environment anytime, run:
echo     venv\Scripts\activate
echo.
echo To start fine-tuning, run:
echo     python train_road_defects.py
echo =======================================================

pause
