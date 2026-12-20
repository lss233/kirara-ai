param([Parameter(Mandatory)][string]$Archive)

$ErrorActionPreference = 'Stop'
$root = Join-Path $env:RUNNER_TEMP 'kirara quickstart smoke'
$stdout = Join-Path $env:RUNNER_TEMP 'quickstart.stdout.log'
$stderr = Join-Path $env:RUNNER_TEMP 'quickstart.stderr.log'
$body = Join-Path $env:RUNNER_TEMP 'quickstart-index.html'
$process = $null
try {
    Expand-Archive -LiteralPath $Archive -DestinationPath $root
    $launcher = Get-ChildItem -LiteralPath $root -Filter '*.cmd' -File | Select-Object -First 1
    if (-not $launcher) { throw 'Quickstart launcher is missing' }
    foreach ($binary in 'ffmpeg', 'ffprobe') {
        & (Join-Path $root "ffmpeg/bin/$binary.exe") -version
        if ($LASTEXITCODE -ne 0) { throw "$binary failed to run" }
    }

    # Use the same existing data directory a user would carry forward.
    $marker = Join-Path $root 'data/smoke-keep.txt'
    Set-Content -LiteralPath $marker -Value 'keep existing data'
    Set-Content -LiteralPath (Join-Path $root 'data/config.yaml') -Value @'
web:
  host: 127.0.0.1
  port: 38080
'@
    $process = Start-Process -FilePath $env:ComSpec -ArgumentList "/d /c `"$($launcher.Name)`"" `
        -WorkingDirectory $root -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $ready = $false
    for ($attempt = 0; $attempt -lt 60 -and -not $process.HasExited; $attempt++) {
        try {
            Invoke-WebRequest -Uri 'http://127.0.0.1:38080/' -TimeoutSec 2 -OutFile $body
            $ready = $true
            break
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    if (-not $ready) { throw 'Quickstart WebUI did not start on the existing config port' }

    $served = (Get-FileHash -LiteralPath $body -Algorithm SHA256).Hash
    $expected = (Get-FileHash -LiteralPath (Join-Path $root 'web/index.html') -Algorithm SHA256).Hash
    if ($served -ne $expected) { throw 'Quickstart served something other than the packaged WebUI' }
    if ((Get-Content -LiteralPath $marker -Raw).Trim() -ne 'keep existing data') {
        throw 'Existing user data was not retained'
    }
} finally {
    if ($process -and -not $process.HasExited) {
        & taskkill.exe /PID $process.Id /T /F
        $global:LASTEXITCODE = 0
    }
    foreach ($log in $stdout, $stderr) {
        if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 80 }
    }
}
