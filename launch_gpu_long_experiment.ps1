$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Output = Join-Path $Root "experiment_results\gpu_long_20260808"
$PidFile = Join-Path $Output "process.pid"
$StdoutLog = Join-Path $Output "stdout.log"
$StderrLog = Join-Path $Output "stderr.log"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Virtual environment not found."
}
if (-not (Test-Path -LiteralPath (Join-Path $Root "experiment_data\flameye_large\manifest.jsonl"))) {
    throw "Large dataset is not ready. Run prepare_experiment_dataset.py --profile large first."
}
if (Test-Path -LiteralPath $PidFile) {
    $ExistingPid = [int](Get-Content -LiteralPath $PidFile -Raw)
    if (Get-Process -Id $ExistingPid -ErrorAction SilentlyContinue) {
        throw "GPU experiment is already running with PID $ExistingPid."
    }
}

New-Item -ItemType Directory -Path $Output -Force | Out-Null
$Arguments = @(
    "-u",
    "run_gpu_long_experiment.py",
    "--standard-hours", "1.50",
    "--optimized-hours", "3.75",
    "--imgsz", "768",
    "--batch", "8",
    "--workers", "4",
    "--device", "0"
)
$StartParameters = @{
    FilePath = $Python
    ArgumentList = $Arguments
    WorkingDirectory = $Root
    WindowStyle = "Hidden"
    RedirectStandardOutput = $StdoutLog
    RedirectStandardError = $StderrLog
    PassThru = $true
}
$Process = Start-Process @StartParameters
$Process.Id | Set-Content -LiteralPath $PidFile -Encoding ascii
Write-Host "GPU experiment started. PID=$($Process.Id)" -ForegroundColor Green
Write-Host "Status: $Output\status.json"
Write-Host "Log: $StdoutLog"
