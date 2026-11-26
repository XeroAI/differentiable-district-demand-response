# Install CUDA PyTorch for GTX 950M (retry-safe)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "Installing torch 2.3.1+cu118 (~2.7 GB, may take 30-60 min on slow connections)..."
.\.venv\Scripts\pip.exe uninstall torch -y
.\.venv\Scripts\pip.exe install torch==2.3.1+cu118 `
    --index-url https://download.pytorch.org/whl/cu118 `
    --default-timeout 1000

Write-Host "`nVerifying GPU..."
.\.venv\Scripts\python.exe scripts\check_gpu.py
