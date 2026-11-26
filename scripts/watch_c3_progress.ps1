# Watch Path-2 C3 logged scaling progress (shows X/80 done + latest log lines).
# Usage: powershell -File scripts\watch_c3_progress.ps1

$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path $PSScriptRoot -Parent
if (-not (Test-Path (Join-Path $root "results\path2"))) {
  $root = "C:\Users\XeroAI\pythonProject\dynamic_electricity_pricing"
}
$json = Join-Path $root "results\path2\c3\scaling_results_logged.json"
$log  = Join-Path $root "results\path2\logs\c3_logged_scaling.log"

Write-Host "Watching C3 progress. Ctrl+C to stop." -ForegroundColor Cyan
Write-Host "JSON: $json"
Write-Host "LOG:  $log"
Write-Host ""

while ($true) {
  $done = "?"
  $total = "80"
  $cellHint = ""
  if (Test-Path $json) {
    try {
      $j = Get-Content $json -Raw | ConvertFrom-Json
      if ($j.progress) {
        $done = $j.progress.done
        $total = $j.progress.total
      } else {
        $done = @($j.cells).Count
      }
    } catch {}
  }
  $alive = $null -ne (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "run_path2_c3_attention_scaling" })
  $status = if ($alive) { "RUNNING" } else { "STOPPED" }

  Clear-Host
  Write-Host ("C3 logged scaling: {0}/{1} done  [{2}]" -f $done, $total, $status) -ForegroundColor Green
  Write-Host ("Updated: {0}" -f (Get-Date -Format "HH:mm:ss"))
  Write-Host ""
  Write-Host "--- latest log ---" -ForegroundColor DarkGray
  if (Test-Path $log) {
    Get-Content $log -Tail 12
  } else {
    Write-Host "(log not found yet)"
  }
  Start-Sleep -Seconds 15
}
