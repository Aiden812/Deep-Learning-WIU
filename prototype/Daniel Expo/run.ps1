<#
SmileCheck SG (Expo) — one command to run everything.

  .\run.ps1                dev    (default) opens http://localhost:8081. Saved edits show up by
                                      themselves, in the pages and in the server: no restarts
  .\run.ps1 phone          phone  the same for a phone: scan the QR in Expo Go
  .\run.ps1 web            web    the finished build, for demos and other devices on the Wi-Fi:
                                      build if needed, serve on http://127.0.0.1:8713. No live edits

The mode is also accepted as -Mode <web|dev|phone>.

Switches:
  -Rebuild     force `npx expo export -p web` even when dist/ is up to date (web mode)
  -Setup       force reinstall of the Python and npm dependencies
  -NoBrowser   don't open the web page automatically (web mode)

Installs what's missing on first run (npm install, and the Python requirements from
models/classifier/demo/Daniel/Codex/requirements.txt if the screening imports fail).
Honours PROTO_PORT; otherwise the screening server is expected on 127.0.0.1:8713.
If this app's server is already answering, it is reused instead of started again. A server from
before accounts were added is refused: stop it first.

In web mode the server runs in this window: Ctrl+C stops it. In dev/phone mode the
server (live.py) runs in its own window and this script closes it when expo exits.

If script execution is blocked, run:  powershell -ExecutionPolicy Bypass -File run.ps1
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [Alias("Mode")]
    [ValidateSet("web", "dev", "phone")]
    [string]$Param = "dev",
    [switch]$Rebuild,
    [switch]$Setup,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent (Split-Path -Parent $Here)
$Req  = Join-Path $Root "models\classifier\demo\Daniel\Codex\requirements.txt"
$Port = if ($env:PROTO_PORT) { [int]$env:PROTO_PORT } else { 8713 }
$Url  = "http://127.0.0.1:$Port"

function Test-Server {
    try { (Invoke-WebRequest -UseBasicParsing "$Url/api/health" -TimeoutSec 2).StatusCode -eq 200 }
    catch { $false }
}

# True when the running server has accounts. An older one would leave the app unable to sign in.
function Assert-CurrentServer {
    $meta = $null
    try { $meta = Invoke-RestMethod "$Url/api/meta" -TimeoutSec 5 } catch { }
    if (-not $meta -or -not $meta.features) {
        throw "An older SmileCheck server is running at $Url. Stop it (Ctrl+C in its window), then run this again."
    }
}

# True when the running server is live.py, which picks up edits.
function Test-Live {
    try { (Invoke-RestMethod "$Url/api/live" -TimeoutSec 5).live -eq $true }
    catch { $false }
}

# True when dist/ is missing or older than the app's source.
function Test-StaleBuild {
    $index = Join-Path $Here "dist\index.html"
    if (-not (Test-Path $index)) { return $true }
    $built = (Get-Item $index).LastWriteTime
    $files = @(Get-ChildItem (Join-Path $Here "src") -Recurse -File) + @(Get-Item (Join-Path $Here "app.json"), (Join-Path $Here "package.json"))
    [bool]($files | Where-Object { $_.LastWriteTime -gt $built } | Select-Object -First 1)
}

# --- dependencies (only when missing, or with -Setup) ------------------------------------
if ($Setup -or -not (Test-Path (Join-Path $Here "node_modules\expo-router"))) {
    Write-Host "==> npm install (dependencies are installed in prototype\Daniel Expo\node_modules)" -ForegroundColor Cyan
    Push-Location $Here
    npm install
    $rc = $LASTEXITCODE
    Pop-Location
    if ($rc) { throw "npm install failed" }
}

& python -c "import dotenv, requests, fastapi, uvicorn, multipart, torch, torchvision, numpy, PIL, ultralytics, transformers, cv2" 2>$null
if ($Setup -or $LASTEXITCODE -ne 0) {
    Write-Host "==> installing Python screening dependencies (the first run downloads torch, so it can take a while)" -ForegroundColor Cyan
    & python -m pip install -r $Req
    if ($LASTEXITCODE) { throw "pip install -r $Req failed" }
}

# --- per-mode ----------------------------------------------------------------------------
switch ($Param) {
    "web" {
        $running = Test-Server
        if ($running) { Assert-CurrentServer }
        if ($Rebuild -or (Test-StaleBuild)) {
            Write-Host "==> building the web app (npx expo export -p web)" -ForegroundColor Cyan
            Push-Location $Here
            npx expo export -p web
            $rc = $LASTEXITCODE
            Pop-Location
            if ($rc) { throw "npx expo export -p web failed" }
        }
        if ($running) {
            Write-Host "==> screening server already running at $Url" -ForegroundColor DarkGray
            if (-not $NoBrowser) { Start-Process $Url }
        }
        else {
            if (-not $NoBrowser) {
                # open the page as soon as the server answers (model loading takes a moment)
                $job = Start-Job -ArgumentList $Url {
                    param($u)
                    for ($i = 0; $i -lt 240; $i++) {
                        try { Invoke-WebRequest -UseBasicParsing "$u/api/health" -TimeoutSec 2 | Out-Null; Start-Process $u; break }
                        catch { Start-Sleep -Milliseconds 500 }
                    }
                }
            }
            Write-Host "==> starting the screening server. $Url opens itself when ready. Ctrl+C stops it." -ForegroundColor Green
            Push-Location $Root
            try { & python "prototype\Daniel Expo\server.py" }
            finally {
                Pop-Location
                if ($job) { Remove-Job $job -Force -ErrorAction SilentlyContinue }
            }
        }
    }

    { $_ -in "dev", "phone" } {
        $svc = $null
        if (Test-Server) {
            if (-not (Test-Live)) {
                throw "A server that doesn't pick up edits is already running at $Url. Stop it once (Ctrl+C in its window), then run this again."
            }
            Write-Host "==> live screening server already running at $Url" -ForegroundColor DarkGray
        }
        else {
            Write-Host "==> starting the screening server in its own window ($Url)" -ForegroundColor Cyan
            $svc = Start-Process python -ArgumentList "`"$Here\live.py`"" -WorkingDirectory $Root -PassThru
            $ready = $false
            for ($i = 0; $i -lt 240; $i++) {   # model loading can take a minute
                if (Test-Server) { $ready = $true; break }
                if ($svc.HasExited) { throw "screening server exited (code $($svc.ExitCode)) - see its window for the error" }
                Start-Sleep -Milliseconds 500
            }
            if (-not $ready) { throw "screening server did not answer $Url/api/health within 2 minutes" }
        }
        try {
            Push-Location $Here
            if ($Param -eq "dev") {
                Write-Host "==> npx expo start --web -> http://localhost:8081 (Ctrl+C stops it, and the server)" -ForegroundColor Green
                npx expo start --web
            }
            else {
                Write-Host "==> npx expo start - scan the QR with Expo Go (same Wi-Fi). Ctrl+C stops it, and the server." -ForegroundColor Green
                npx expo start
            }
            Pop-Location
        }
        finally {
            if ($svc -and -not $svc.HasExited) {
                Write-Host "==> stopping the screening server" -ForegroundColor DarkGray
                Stop-Process -Id $svc.Id -ErrorAction SilentlyContinue
            }
        }
    }
}
