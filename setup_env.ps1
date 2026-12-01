Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "Setting up Python Virtual Environment for YOLO Training" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan

Set-Location -Path $PSScriptRoot

# 1. Verify Python is installed
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python was not found in PATH. Please install Python 3.10+ and add it to PATH." -ForegroundColor Red
    exit 1
}

# 2. Create venv
if (-not (Test-Path "venv")) {
    Write-Host "[1/4] Creating virtual environment 'venv'..." -ForegroundColor Yellow
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to create virtual environment." -ForegroundColor Red
        exit 1
    }
    Write-Host "Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "[1/4] Virtual environment 'venv' already exists." -ForegroundColor Gray
}

# 3. Activate venv
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

# 4. Upgrade pip
Write-Host "[3/4] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# 5. Install PyTorch with CUDA & requirements
Write-Host "[4/4] Installing dependencies from requirements.txt..." -ForegroundColor Yellow
Write-Host "Installing PyTorch with CUDA 12.8 support for RTX 50-series Blackwell..." -ForegroundColor Gray
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

# 6. Verify Installation
Write-Host "`n=======================================================" -ForegroundColor Cyan
Write-Host "Verifying PyTorch & CUDA Accelerator Status..." -ForegroundColor Cyan
python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available : {torch.cuda.is_available()}'); print(f'Device Name    : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''CPU''}')"
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "`n[DONE] Setup complete!" -ForegroundColor Green
Write-Host "To activate this venv anytime, run:" -ForegroundColor White
Write-Host "    .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "`nTo start training, run:" -ForegroundColor White
Write-Host "    python train_road_defects.py" -ForegroundColor Yellow
