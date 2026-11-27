# One-command local start for Windows (PowerShell 5.1 or 7+):
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
#
# Native tools (python, pip) write warnings to stderr. Windows PowerShell 5.1 turns that into
# a terminating error when $ErrorActionPreference is "Stop", so this script keeps the default
# and checks $LASTEXITCODE explicitly instead.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$Port = if ($env:PORT) { $env:PORT } else { "8765" }

function Fail($msg) { Write-Host ""; Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }
function Step($msg) { Write-Host "-> $msg" -ForegroundColor Cyan }

# --- find Python 3.11+ ---------------------------------------------------------------
$pyExe = $null; $pyArgs = @()
foreach ($cand in @("py -3", "python", "python3")) {
    $parts = $cand.Split(" ")
    $exeName = $parts[0]
    $rest = @($parts | Select-Object -Skip 1)
    if (Get-Command $exeName -ErrorAction SilentlyContinue) {
        & $exeName @rest -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { $pyExe = $exeName; $pyArgs = $rest; break }
    }
}
if (-not $pyExe) { Fail "Python 3.11 or newer is required. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH')." }

# --- virtual environment ----------------------------------------------------------------
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Step "Creating virtual environment (.venv)"
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) { Fail "Could not create the virtual environment." }
}

Step "Upgrading pip"
& $venvPy -m pip install --quiet --upgrade pip setuptools wheel 2>&1 | Out-Null

Step "Installing repo2demo (first run takes a minute)"
& $venvPy -m pip install --quiet -e . 2>&1 | Where-Object { $_ -match "ERROR|error:" } | ForEach-Object { Write-Host $_ }
if ($LASTEXITCODE -ne 0) { Fail "pip install failed. Re-run with: .\.venv\Scripts\python.exe -m pip install -e ." }

# --- optional natural voice (Piper) -------------------------------------------------------
& $venvPy -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('piper') else 1)"
if ($LASTEXITCODE -ne 0) {
    Step "Installing the Piper neural voice (optional)"
    & $venvPy -m pip install --quiet "piper-tts>=1.2" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Host "   Piper is not available for this Python; the built-in Windows voice will be used." -ForegroundColor Yellow }
}

# --- ffmpeg (needed for the video) ---------------------------------------------------------
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Host "ffmpeg was not found. Slides and docs will work, but the video needs it:" -ForegroundColor Yellow
    Write-Host "    winget install Gyan.FFmpeg" -ForegroundColor Yellow
    Write-Host "  then close and reopen this terminal and run .\run.ps1 again." -ForegroundColor Yellow
    Write-Host ""
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "git was not found: GitHub links will not work until you run  winget install Git.Git" -ForegroundColor Yellow
}

$exe = Join-Path $PSScriptRoot ".venv\Scripts\repo2demo.exe"
& $exe doctor
$url = "http://127.0.0.1:$Port"
Write-Host ""
Write-Host "repo2demo is starting at $url  (Ctrl+C to stop)" -ForegroundColor Green
Start-Job -ScriptBlock { param($u) Start-Sleep 3; Start-Process $u } -ArgumentList $url | Out-Null
& $exe serve --port $Port
