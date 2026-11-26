# Chains remaining v5 GPU jobs after pinned-alpha C4 finishes.
# Usage: powershell -File scripts/run_path2_v5_remaining.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:PYTHONUNBUFFERED = "1"
$py = ".\.venv\Scripts\python.exe"
$logDir = "results\path2\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Run-Step($name, $argsList) {
  Write-Host "=== $name ==="
  & $py @argsList 2>&1 | Tee-Object -FilePath "$logDir\${name}.log"
  if ($LASTEXITCODE -ne 0) { throw "$name failed with $LASTEXITCODE" }
}

# M3: pinned-alpha Attention settlement + DR matrix (n=5)
Run-Step "c4_pinned" @(
  "scripts\run_path2_c4_settlement.py",
  "--fix-alpha", "1.0",
  "--algorithms", "attention_maddpg",
  "--seeds", "11,22,33,42,44",
  "--resume"
)

# M4: full C3 logged + checkpoints
Run-Step "c3_logged" @(
  "scripts\run_path2_c3_attention_scaling.py",
  "--resume",
  "--budget", "both"
)

# Optional: free-alpha C4 logged refresh (skip DR if hybrid grid already frozen)
Run-Step "c4_logged" @(
  "scripts\run_path2_c4_settlement.py",
  "--resume",
  "--seeds", "11,22,33,42,44,55,66,77,88,99"
)

& $py scripts\generate_path2_result_figures.py
& $py scripts\generate_path2_learning_curves.py
Write-Host "v5 remaining pipeline complete."
