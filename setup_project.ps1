$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

Set-Location $Root

if (-not (Test-Path -LiteralPath $VenvPython)) {
    $PythonCommand = $null
    $PythonPrefix = @()

    if (Get-Command python -ErrorAction SilentlyContinue) {
        $PythonCommand = "python"
    }
    elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $PythonCommand = "py"
        $PythonPrefix = @("-3.12")
    }
    else {
        throw "Python was not found. Install 64-bit Python 3.12 and rerun this script."
    }

    & $PythonCommand @PythonPrefix -m venv .venv
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r requirements.txt
& $VenvPython download_model.py
& $VenvPython verify_install.py

Write-Host "Setup completed. Start the webcam demo with: .\run_webcam.ps1" -ForegroundColor Green
