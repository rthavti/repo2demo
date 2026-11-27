# One-command local start for Windows (PowerShell):
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Port = if ($env:PORT) { $env:PORT } else { "8765" }

$py = Get-Command py -ErrorAction SilentlyContinue
$python = if ($py) { "py -3" } else { "python" }

if (-not (Test-Path ".venv")) {
    Write-Host "• Creating virtual environment (.venv)"
    Invoke-Expression "$python -m venv .venv"
}
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --quiet --upgrade pip
Write-Host "• Installing repo2demo"
& $venvPy -m pip install --quiet -e .
& $venvPy -c "import piper" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "• Installing the Piper neural voice (optional)"
    & $venvPy -m pip install --quiet "piper-tts>=1.2"
    if ($LASTEXITCODE -ne 0) { Write-Host "  (Piper unavailable; using Windows voices instead)" }
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "ffmpeg not found - slides and docs will work, but the video needs it:" -ForegroundColor Yellow
    Write-Host "    winget install Gyan.FFmpeg     (then open a new terminal)" -ForegroundColor Yellow
    Write-Host ""
}

& ".\.venv\Scripts\repo2demo.exe" doctor
Start-Job -ScriptBlock { param($u) Start-Sleep 2; Start-Process $u } -ArgumentList "http://127.0.0.1:$Port" | Out-Null
& ".\.venv\Scripts\repo2demo.exe" serve --port $Port
