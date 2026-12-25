#!/usr/bin/env pwsh
# Rollback script to undo crate separation

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Crate Separation Rollback" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

$confirm = Read-Host "This will DELETE the three new crates. Are you sure? (yes/no)"
if ($confirm -ne "yes") {
    Write-Host "Rollback cancelled." -ForegroundColor Yellow
    exit 0
}

Write-Host ""
Write-Host "[1/2] Removing new crate directories..." -ForegroundColor Yellow

$crateDirs = @(
    "crates\ffi-analysis",
    "crates\ffi-bindings-gen-rust",
    "crates\safe-wrappers-gen-rust"
)

foreach ($dir in $crateDirs) {
    if (Test-Path $dir) {
        Remove-Item -Path $dir -Recurse -Force
        Write-Host "  Removed: $dir" -ForegroundColor Gray
    }
}

Write-Host "✓ Crate directories removed" -ForegroundColor Green

Write-Host ""
Write-Host "[2/2] Restoring workspace Cargo.toml..." -ForegroundColor Yellow

$cargoToml = "Cargo.toml"
$content = Get-Content -Path $cargoToml -Raw

# Remove the three new members
$content = $content -replace ',?\s*"crates/ffi-analysis"', ''
$content = $content -replace ',?\s*"crates/ffi-bindings-gen-rust"', ''
$content = $content -replace ',?\s*"crates/safe-wrappers-gen-rust"', ''

Set-Content -Path $cargoToml -Value $content -NoNewline
Write-Host "✓ Workspace Cargo.toml restored" -ForegroundColor Green

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Rollback Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Original monolithic structure restored." -ForegroundColor White
Write-Host "Run: cargo check --workspace" -ForegroundColor Yellow
Write-Host ""
