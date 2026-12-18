# PowerShell startup script for CropGuard API & Dashboard
# Usage: .\run_demo.ps1

Set-Location $PSScriptRoot

Write-Host "========================================" -ForegroundColor Green
Write-Host "🌾 Starting CropGuard Demonstration... 🌾" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# Resolve a Python interpreter that can actually run the app.
# 1. Prefer the project's .venv, but only when it is fully provisioned.
# 2. Skip "python.exe" in %LOCALAPPDATA%\Microsoft\WindowsApps: that is a Store
#    alias stub which exits 9009 with "Python was not found".
function Test-PythonImports {
    param([string]$Exe, [string]$Modules)
    & $Exe -c "import $Modules" 2>$null
    return ($LASTEXITCODE -eq 0)
}

$requiredModules = "fastapi, uvicorn, streamlit"
$projectVenv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$hasVenv = Test-Path $projectVenv

$systemCandidates = @()
if ($env:CROPGUARD_PYTHON) { $systemCandidates += $env:CROPGUARD_PYTHON }
$systemCandidates += Get-Command python -All -ErrorAction SilentlyContinue |
    Where-Object { $_.Source -notlike "*\WindowsApps\*" } |
    Select-Object -ExpandProperty Source
$systemCandidates += Get-ChildItem "$env:LOCALAPPDATA\Python\pythoncore-*\python.exe" -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty FullName
$systemCandidates = $systemCandidates | Where-Object { Test-Path $_ } | Select-Object -Unique

$pythonExe = $null
if ($hasVenv -and (Test-PythonImports $projectVenv $requiredModules)) {
    $pythonExe = $projectVenv
} else {
    $pythonExe = $systemCandidates | Where-Object { Test-PythonImports $_ $requiredModules } | Select-Object -First 1
    if (-not $pythonExe) {
        # Fall back to any working interpreter so the failure surfaces from pip/uvicorn, not from here.
        $pythonExe = $systemCandidates | Where-Object { Test-PythonImports $_ "sys" } | Select-Object -First 1
    }
}

if (-not $pythonExe) {
    Write-Host "ERROR: No working Python interpreter found." -ForegroundColor Red
    Write-Host "Install Python, or set CROPGUARD_PYTHON to the full path of python.exe." -ForegroundColor Yellow
    exit 1
}

Write-Host "Using Python: $pythonExe" -ForegroundColor DarkGray
if ($hasVenv -and $pythonExe -ne $projectVenv) {
    Write-Host "Note: .venv is not fully provisioned yet, so the system interpreter is used." -ForegroundColor DarkYellow
    Write-Host "      To finish it: .\.venv\Scripts\python.exe -m pip install -r requirements.txt" -ForegroundColor DarkYellow
}

# 1. Check if an API server is already running on port 8000
$existingConn = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
$startedProcess = $null

if ($existingConn) {
    Write-Host "`n[1/2] API server already running on port 8000 (PID: $($existingConn.OwningProcess)). Using existing instance." -ForegroundColor Green
} else {
    Write-Host "`n[1/2] Launching CropGuard FastAPI backend on http://127.0.0.1:8000..." -ForegroundColor Cyan
    $apiLog = Join-Path $env:TEMP "cropguard-api.log"
    $startedProcess = Start-Process -FilePath $pythonExe -ArgumentList "-m uvicorn app.main:app --host 127.0.0.1 --port 8000" `
        -NoNewWindow -PassThru -RedirectStandardOutput $apiLog -RedirectStandardError "$apiLog.err"
}

# Wait for API readiness (torch + model load can take ~20-30s on a cold start)
$waitSeconds = 60
$deadline = (Get-Date).AddSeconds($waitSeconds)
$apiReady = $false
while ((Get-Date) -lt $deadline -and -not $apiReady) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if ($resp.StatusCode -eq 200) {
            $apiReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 1000
    }
}

if ($apiReady) {
    Write-Host "Backend API is online and healthy!" -ForegroundColor Green
} else {
    Write-Host "Warning: Backend API did not respond on http://127.0.0.1:8000/health in time." -ForegroundColor Yellow
    if ($startedProcess -and $startedProcess.HasExited) {
        Write-Host "Backend process exited with code $($startedProcess.ExitCode). See $apiLog.err" -ForegroundColor Yellow
    } else {
        Write-Host "Backend may still be loading (torch + model). Check $apiLog and $apiLog.err" -ForegroundColor Yellow
    }
}

# 2. Start Streamlit Dashboard
Write-Host "`n[2/2] Launching CropGuard Streamlit Dashboard on http://localhost:8501..." -ForegroundColor Cyan
Write-Host "Press Ctrl+C in this terminal when finished to exit.`n" -ForegroundColor Yellow

try {
    & $pythonExe -m streamlit run dashboard/app.py
}
finally {
    if ($startedProcess) {
        Write-Host "`nStopping background API server (PID: $($startedProcess.Id))..." -ForegroundColor Red
        Stop-Process -Id $startedProcess.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "CropGuard stopped safely." -ForegroundColor Green
}
