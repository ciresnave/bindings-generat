# GPU Detection and Validation Script for Integration Testing
# Checks if NVIDIA GPU is available and provides system information

Write-Host "=== GPU Detection for Integration Testing ===" -ForegroundColor Cyan
Write-Host ""

# Check if nvidia-smi is available
try {
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction Stop
    Write-Host "✓ NVIDIA drivers installed" -ForegroundColor Green
} catch {
    Write-Host "✗ NVIDIA drivers not found" -ForegroundColor Red
    Write-Host "  Please install NVIDIA drivers from: https://www.nvidia.com/download/index.aspx" -ForegroundColor Yellow
    exit 1
}

# Get GPU information
Write-Host ""
Write-Host "GPU Information:" -ForegroundColor Cyan
Write-Host "----------------" -ForegroundColor Cyan

try {
    $gpuInfo = nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.free --format=csv,noheader 2>&1
    
    if ($LASTEXITCODE -eq 0) {
        $info = $gpuInfo -split ','
        Write-Host "  Model:              $($info[0].Trim())" -ForegroundColor White
        Write-Host "  Compute Capability: $($info[1].Trim())" -ForegroundColor White
        Write-Host "  Driver Version:     $($info[2].Trim())" -ForegroundColor White
        Write-Host "  Total VRAM:         $($info[3].Trim())" -ForegroundColor White
        Write-Host "  Available VRAM:     $($info[4].Trim())" -ForegroundColor White
    } else {
        Write-Host "  Failed to query GPU: $gpuInfo" -ForegroundColor Red
        exit 1
    }
} catch {
    Write-Host "  Error querying GPU: $_" -ForegroundColor Red
    exit 1
}

# Check CUDA installation
Write-Host ""
Write-Host "CUDA Installation:" -ForegroundColor Cyan
Write-Host "------------------" -ForegroundColor Cyan

try {
    $nvcc = Get-Command nvcc -ErrorAction Stop
    $cudaVersion = nvcc --version 2>&1 | Select-String "release" | ForEach-Object { $_.ToString() }
    Write-Host "✓ CUDA Toolkit installed" -ForegroundColor Green
    Write-Host "  $cudaVersion" -ForegroundColor White
} catch {
    Write-Host "✗ CUDA Toolkit not found" -ForegroundColor Yellow
    Write-Host "  Install from: https://developer.nvidia.com/cuda-downloads" -ForegroundColor Yellow
    Write-Host "  Note: Runtime tests may still work with CUDA runtime libraries" -ForegroundColor Gray
}

# Check for CUDA runtime libraries
Write-Host ""
Write-Host "CUDA Runtime Libraries:" -ForegroundColor Cyan
Write-Host "-----------------------" -ForegroundColor Cyan

$cudaLibs = @("cudart64_12.dll", "cudart64_11.dll", "cudart64_10.dll")
$foundCudaLib = $false

foreach ($lib in $cudaLibs) {
    $searchPath = $env:PATH -split ';'
    foreach ($path in $searchPath) {
        if (Test-Path "$path\$lib" -ErrorAction SilentlyContinue) {
            Write-Host "✓ Found $lib in $path" -ForegroundColor Green
            $foundCudaLib = $true
            break
        }
    }
    if ($foundCudaLib) { break }
}

if (-not $foundCudaLib) {
    Write-Host "✗ CUDA runtime libraries not found in PATH" -ForegroundColor Yellow
    Write-Host "  Add CUDA bin directory to PATH" -ForegroundColor Yellow
}

# Check Vulkan
Write-Host ""
Write-Host "Vulkan Support:" -ForegroundColor Cyan
Write-Host "---------------" -ForegroundColor Cyan

if (Test-Path "$env:VULKAN_SDK" -ErrorAction SilentlyContinue) {
    Write-Host "✓ Vulkan SDK installed: $env:VULKAN_SDK" -ForegroundColor Green
} else {
    Write-Host "✗ Vulkan SDK not found" -ForegroundColor Yellow
    Write-Host "  Install from: https://vulkan.lunarg.com/" -ForegroundColor Yellow
}

# Test GPU availability
Write-Host ""
Write-Host "GPU Availability Test:" -ForegroundColor Cyan
Write-Host "----------------------" -ForegroundColor Cyan

try {
    $deviceCount = nvidia-smi --query-gpu=count --format=csv,noheader 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ $deviceCount GPU(s) available for testing" -ForegroundColor Green
    } else {
        Write-Host "✗ Failed to query device count" -ForegroundColor Red
    }
} catch {
    Write-Host "✗ Error checking GPU availability: $_" -ForegroundColor Red
}

# Recommendations
Write-Host ""
Write-Host "Integration Testing Recommendations:" -ForegroundColor Cyan
Write-Host "------------------------------------" -ForegroundColor Cyan

$vramMB = 0
try {
    $vramStr = nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>&1
    $vramMB = [int]$vramStr
} catch {
    $vramMB = 0
}

if ($vramMB -ge 4096) {
    Write-Host "✓ Sufficient VRAM ($vramMB MB) for full test suite" -ForegroundColor Green
    Write-Host "  Recommended command:" -ForegroundColor White
    Write-Host "  cargo test --features runtime-tests -- --test-threads=1" -ForegroundColor Gray
} elseif ($vramMB -ge 2048) {
    Write-Host "⚠ Limited VRAM ($vramMB MB) - run basic tests only" -ForegroundColor Yellow
    Write-Host "  Recommended command:" -ForegroundColor White
    Write-Host "  cargo test --features runtime-tests -- --test-threads=1 --skip stress" -ForegroundColor Gray
} else {
    Write-Host "⚠ Low VRAM ($vramMB MB) - GPU tests may fail" -ForegroundColor Yellow
    Write-Host "  Consider running tests without GPU validation" -ForegroundColor White
}

# Check for other GPU processes
Write-Host ""
Write-Host "GPU Processes:" -ForegroundColor Cyan
Write-Host "--------------" -ForegroundColor Cyan

try {
    $processes = nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>&1
    if ($processes -and $processes.Length -gt 0) {
        Write-Host "⚠ Other processes using GPU:" -ForegroundColor Yellow
        Write-Host $processes -ForegroundColor Gray
        Write-Host "  Recommend closing other GPU applications before running tests" -ForegroundColor Yellow
    } else {
        Write-Host "✓ No other GPU processes detected" -ForegroundColor Green
    }
} catch {
    Write-Host "  Could not check GPU processes" -ForegroundColor Gray
}

Write-Host ""
Write-Host "=== Ready for GPU Integration Testing ===" -ForegroundColor Cyan
Write-Host ""
