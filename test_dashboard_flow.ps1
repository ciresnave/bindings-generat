# Test the dashboard interactive flow
param(
    [switch]$SkipResume = $false
)

$ErrorActionPreference = 'Continue'

# Start the generator in a background job
Write-Host "Starting bindings-generat..."
$job = Start-Job -ScriptBlock {
    cd "C:\Users\cires\OneDrive\Documents\projects\bindings-generat"
    .\target\release\bindings-generat.exe 'C:\Users\cires\.cudnn\9.16.0' --output '.\cudnn-sys-test' 2>&1
}

# Wait for the process to reach the Discovery pause point
Write-Host "Waiting 10 seconds for Discovery phase to be reached..."
Start-Sleep -Seconds 10

# Get the output so far
$output = $job | Receive-Job
Write-Host "=== OUTPUT SO FAR ==="
Write-Host $output
Write-Host ""

# Check if process is still running
if ($job.State -eq 'Running') {
    Write-Host "Process is running and paused at Discovery phase"
    
    if (-not $SkipResume) {
        Write-Host "Sending resume signal via /api/resume endpoint..."
        try {
            $response = Invoke-WebRequest -Uri "http://localhost:8080/api/resume" -Method POST -UseBasicParsing -TimeoutSec 5
            Write-Host "Resume response: $($response.StatusCode)"
        } catch {
            Write-Host "ERROR sending resume: $_"
        }
        
        Write-Host "Waiting 30 seconds for next phase..."
        Start-Sleep -Seconds 30
        
        $newOutput = $job | Receive-Job
        if ($newOutput) {
            Write-Host "=== NEW OUTPUT AFTER RESUME ==="
            Write-Host $newOutput
        }
    }
    
    # Stop the job if it's still running
    if ($job.State -eq 'Running') {
        Write-Host "Stopping job..."
        Stop-Job -Job $job
    }
}

# Cleanup
Remove-Job -Job $job
