Write-Host "Starting bindings-generat with dashboard..." -ForegroundColor Green

$env:NO_BROWSER = '1'

$process = Start-Process -FilePath ".\target\release\bindings-generat.exe" `
    -ArgumentList @(".", "--non-interactive", "--no-llm") `
    -RedirectStandardOutput "generator.log" `
    -RedirectStandardError "generator_err.log" `
    -PassThru -NoNewWindow

Write-Host "Generator started with PID: $($process.Id)" -ForegroundColor Cyan
Start-Sleep -Seconds 3

Write-Host "`nTesting Dashboard API..." -ForegroundColor Green

$ErrorActionPreference = 'SilentlyContinue'
$html = Invoke-WebRequest -Uri "http://localhost:8080/" -UseBasicParsing
if ($html) {
    Write-Host "✓ Dashboard HTML loaded" -ForegroundColor Green
}

$status = Invoke-WebRequest -Uri "http://localhost:8080/api/status" -UseBasicParsing
if ($status) {
    $json = $status.Content | ConvertFrom-Json
    Write-Host "Current Phase: $($json.current_phase)" -ForegroundColor Cyan
    Write-Host "✓ API endpoint working" -ForegroundColor Green
}

Write-Host "`nDashboard available at: http://localhost:8080/" -ForegroundColor Cyan
Start-Sleep -Seconds 30
Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
