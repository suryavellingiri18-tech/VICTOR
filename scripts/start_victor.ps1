param(
    [int]$WsPort = 8765,
    [int]$HudPort = 5173,
    [ValidateSet("auto", "kokoro", "sapi")]
    [string]$TtsEngine = "auto",
    [string]$TtsVoice = "bm_george",
    [switch]$Vision,
    [switch]$NoBrowser,
    [switch]$CloudOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$HudDir = Join-Path $RepoRoot "ui\hud"

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment Python not found at $PythonExe"
}
if (-not (Test-Path (Join-Path $HudDir "package.json"))) {
    throw "HUD package.json not found at $HudDir"
}

$backendArgs = @("-m", "core.main", "--hud", "--ws-port", "$WsPort", "--tts-engine", $TtsEngine)
if ($TtsVoice) {
    $backendArgs += @("--tts-voice", $TtsVoice)
}
if ($Vision -and -not $CloudOnly) {
    $backendArgs += "--vision"
}
if ($CloudOnly) {
    $backendArgs += "--cloud-only"
}

$backendProc = $null
$frontendProc = $null
$prevWsToken = $env:VICTOR_WS_TOKEN
$tokenBytes = New-Object byte[] 32
[System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($tokenBytes)
$WsToken = -join ($tokenBytes | ForEach-Object { $_.ToString("x2") })
$env:VICTOR_WS_TOKEN = $WsToken

try {
    Write-Host "[VICTOR] Starting HUD backend on ws://127.0.0.1:$WsPort ..." -ForegroundColor Cyan
    $backendProc = Start-Process -FilePath $PythonExe -ArgumentList $backendArgs -WorkingDirectory $RepoRoot -PassThru -NoNewWindow

    Write-Host "[VICTOR] Starting HUD Vite dev server on http://127.0.0.1:$HudPort ..." -ForegroundColor Cyan
    $frontendProc = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$HudPort", "--strictPort") -WorkingDirectory $HudDir -PassThru -NoNewWindow

    $hudUrl = "http://127.0.0.1:$HudPort/?port=$WsPort#token=$WsToken"
    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        if ($frontendProc.HasExited) {
            throw "Vite dev server exited unexpectedly (code $($frontendProc.ExitCode))."
        }
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$HudPort" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 250
        }
    }

    if ($ready) {
        Write-Host "[VICTOR] HUD ready at $hudUrl (Press Ctrl+C to stop both services)." -ForegroundColor Green
        if (-not $NoBrowser) {
            Start-Process $hudUrl | Out-Null
        }
    } else {
        Write-Warning "[VICTOR] Vite server did not respond in time; processes remain active until Ctrl+C."
    }

    while ($true) {
        if ($backendProc.HasExited -or $frontendProc.HasExited) {
            break
        }
        Start-Sleep -Milliseconds 500
    }
} finally {
    $env:VICTOR_WS_TOKEN = $prevWsToken
    Write-Host "`n[VICTOR] Shutting down HUD processes cleanly..." -ForegroundColor Yellow
    if ($frontendProc -and -not $frontendProc.HasExited) {
        taskkill /PID $frontendProc.Id /T /F 2>$null | Out-Null
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        taskkill /PID $backendProc.Id /T /F 2>$null | Out-Null
    }
    Write-Host "[VICTOR] Stopped." -ForegroundColor Yellow
}
