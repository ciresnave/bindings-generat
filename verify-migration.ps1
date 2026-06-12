#!/usr/bin/env pwsh
# Post-migration verification and fix script

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Post-Migration Verification" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/3] Verifying file counts..." -ForegroundColor Yellow

function Count-RustFiles {
    param([string]$Path)
    return (Get-ChildItem -Path $Path -Filter "*.rs" -Recurse -File | Measure-Object).Count
}

$srcAnalyzer = Count-RustFiles "src\analyzer"
$crateAnalyzer = Count-RustFiles "crates\ffi-analysis\src\analyzer"
Write-Host "  src/analyzer: $srcAnalyzer files" -ForegroundColor Gray
Write-Host "  crates/ffi-analysis/src/analyzer: $crateAnalyzer files" -ForegroundColor Gray

$srcEnrichment = Count-RustFiles "src\enrichment"
$crateEnrichment = Count-RustFiles "crates\ffi-analysis\src\enrichment"
Write-Host "  src/enrichment: $srcEnrichment files" -ForegroundColor Gray
Write-Host "  crates/ffi-analysis/src/enrichment: $crateEnrichment files" -ForegroundColor Gray

$srcFfi = Count-RustFiles "src\ffi"
$crateFfi = Count-RustFiles "crates\ffi-bindings-gen-rust\src\ffi"
Write-Host "  src/ffi: $srcFfi files" -ForegroundColor Gray
Write-Host "  crates/ffi-bindings-gen-rust/src/ffi: $crateFfi files" -ForegroundColor Gray

$srcGenerator = Count-RustFiles "src\generator"
$crateGenerator = Count-RustFiles "crates\safe-wrappers-gen-rust\src\generator"
Write-Host "  src/generator: $srcGenerator files" -ForegroundColor Gray
Write-Host "  crates/safe-wrappers-gen-rust/src/generator: $crateGenerator files" -ForegroundColor Gray

if ($srcAnalyzer -ne $crateAnalyzer) {
    Write-Host "⚠ analyzer file count mismatch!" -ForegroundColor Red
}
if ($srcEnrichment -ne $crateEnrichment) {
    Write-Host "⚠ enrichment file count mismatch!" -ForegroundColor Red
}
if ($srcFfi -ne $crateFfi) {
    Write-Host "⚠ ffi file count mismatch!" -ForegroundColor Red
}
if ($srcGenerator -ne $crateGenerator) {
    Write-Host "⚠ generator file count mismatch!" -ForegroundColor Red
}

Write-Host ""
Write-Host "[2/3] Checking for common import issues..." -ForegroundColor Yellow

# Check for remaining crate::ffi in ffi-analysis
$badImports = Select-String -Path "crates\ffi-analysis\src\**\*.rs" -Pattern "use crate::ffi::" -SimpleMatch
if ($badImports) {
    Write-Host "  Found crate::ffi imports in ffi-analysis (should be c_header_analyzer):" -ForegroundColor Red
    $badImports | ForEach-Object { Write-Host "    $($_.Path):$($_.LineNumber)" -ForegroundColor Gray }
} else {
    Write-Host "  ✓ No crate::ffi imports in ffi-analysis" -ForegroundColor Green
}

# Check for remaining crate::analyzer in safe-wrappers
$badImports = Select-String -Path "crates\safe-wrappers-gen-rust\src\**\*.rs" -Pattern "use crate::analyzer::" -SimpleMatch
if ($badImports) {
    Write-Host "  Found crate::analyzer imports in safe-wrappers (should be ffi_analysis::analyzer):" -ForegroundColor Red
    $badImports | ForEach-Object { Write-Host "    $($_.Path):$($_.LineNumber)" -ForegroundColor Gray }
} else {
    Write-Host "  ✓ No crate::analyzer imports in safe-wrappers" -ForegroundColor Green
}

Write-Host ""
Write-Host "[3/3] Attempting to compile each crate..." -ForegroundColor Yellow

Write-Host "  Checking ffi-analysis..." -ForegroundColor Gray
$result = cargo check -p ffi-analysis 2>&1 | Out-String
if ($LASTEXITCODE -eq 0) {
    Write-Host "    ✓ ffi-analysis compiles" -ForegroundColor Green
} else {
    Write-Host "    ✗ ffi-analysis has errors" -ForegroundColor Red
    $errors = $result | Select-String "error\[" | Select-Object -First 5
    $errors | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
}

Write-Host "  Checking ffi-bindings-gen-rust..." -ForegroundColor Gray
$result = cargo check -p ffi-bindings-gen-rust 2>&1 | Out-String
if ($LASTEXITCODE -eq 0) {
    Write-Host "    ✓ ffi-bindings-gen-rust compiles" -ForegroundColor Green
} else {
    Write-Host "    ✗ ffi-bindings-gen-rust has errors" -ForegroundColor Red
    $errors = $result | Select-String "error\[" | Select-Object -First 5
    $errors | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
}

Write-Host "  Checking safe-wrappers-gen-rust..." -ForegroundColor Gray
$result = cargo check -p safe-wrappers-gen-rust 2>&1 | Out-String
if ($LASTEXITCODE -eq 0) {
    Write-Host "    ✓ safe-wrappers-gen-rust compiles" -ForegroundColor Green
} else {
    Write-Host "    ✗ safe-wrappers-gen-rust has errors" -ForegroundColor Red
    $errors = $result | Select-String "error\[" | Select-Object -First 5
    $errors | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Verification Complete" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "To see detailed errors for a specific crate:" -ForegroundColor Yellow
Write-Host "  cargo check -p ffi-analysis" -ForegroundColor White
Write-Host "  cargo check -p ffi-bindings-gen-rust" -ForegroundColor White
Write-Host "  cargo check -p safe-wrappers-gen-rust" -ForegroundColor White
Write-Host ""
