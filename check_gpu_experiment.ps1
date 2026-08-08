$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Output = Join-Path $Root "experiment_results\gpu_long_20260808"
$PidFile = Join-Path $Output "process.pid"
$StatusFile = Join-Path $Output "status.json"

if (Test-Path -LiteralPath $PidFile) {
    $ExperimentPid = [int](Get-Content -LiteralPath $PidFile -Raw)
    $Process = Get-Process -Id $ExperimentPid -ErrorAction SilentlyContinue
    Write-Host "Process running: $([bool]$Process) (PID=$ExperimentPid)"
}
if (Test-Path -LiteralPath $StatusFile) {
    Get-Content -LiteralPath $StatusFile -Encoding utf8
}
& nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader
