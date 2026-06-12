#!/usr/bin/env pwsh
# Migration script to separate bindings-generat into three workspace crates
# Run this from the workspace root directory

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Crate Separation Migration Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Verify we're in the correct directory
if (-not (Test-Path "Cargo.toml")) {
    Write-Error "Please run this script from the workspace root directory"
    exit 1
}

Write-Host "[1/7] Verifying source directories..." -ForegroundColor Yellow
$requiredDirs = @("src\analyzer", "src\enrichment", "src\ffi", "src\generator", "src\assertions", "src\testing", "src\tooling")
foreach ($dir in $requiredDirs) {
    if (-not (Test-Path $dir)) {
        Write-Error "Required directory not found: $dir"
        exit 1
    }
}
Write-Host "✓ All source directories exist" -ForegroundColor Green

Write-Host ""
Write-Host "[2/7] Creating crate directory structures..." -ForegroundColor Yellow
$crateDirs = @(
    "crates\ffi-analysis\src",
    "crates\ffi-bindings-gen-rust\src",
    "crates\safe-wrappers-gen-rust\src"
)
foreach ($dir in $crateDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        Write-Host "  Created: $dir" -ForegroundColor Gray
    }
}
Write-Host "✓ Directory structures ready" -ForegroundColor Green

Write-Host ""
Write-Host "[3/7] Copying modules to new crates..." -ForegroundColor Yellow

Write-Host "  Copying analyzer/ to ffi-analysis..." -ForegroundColor Gray
if (Test-Path "crates\ffi-analysis\src\analyzer") {
    Remove-Item "crates\ffi-analysis\src\analyzer" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\ffi-analysis\src\analyzer" | Out-Null
Copy-Item -Path "src\analyzer\*" -Destination "crates\ffi-analysis\src\analyzer" -Recurse -Force

Write-Host "  Copying enrichment/ to ffi-analysis..." -ForegroundColor Gray
if (Test-Path "crates\ffi-analysis\src\enrichment") {
    Remove-Item "crates\ffi-analysis\src\enrichment" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\ffi-analysis\src\enrichment" | Out-Null
Copy-Item -Path "src\enrichment\*" -Destination "crates\ffi-analysis\src\enrichment" -Recurse -Force

Write-Host "  Copying ffi/ to ffi-bindings-gen-rust..." -ForegroundColor Gray
if (Test-Path "crates\ffi-bindings-gen-rust\src\ffi") {
    Remove-Item "crates\ffi-bindings-gen-rust\src\ffi" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\ffi-bindings-gen-rust\src\ffi" | Out-Null
Copy-Item -Path "src\ffi\*" -Destination "crates\ffi-bindings-gen-rust\src\ffi" -Recurse -Force

Write-Host "  Copying generator/ to safe-wrappers-gen-rust..." -ForegroundColor Gray
if (Test-Path "crates\safe-wrappers-gen-rust\src\generator") {
    Remove-Item "crates\safe-wrappers-gen-rust\src\generator" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\safe-wrappers-gen-rust\src\generator" | Out-Null
Copy-Item -Path "src\generator\*" -Destination "crates\safe-wrappers-gen-rust\src\generator" -Recurse -Force

Write-Host "  Copying assertions/ to safe-wrappers-gen-rust..." -ForegroundColor Gray
if (Test-Path "crates\safe-wrappers-gen-rust\src\assertions") {
    Remove-Item "crates\safe-wrappers-gen-rust\src\assertions" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\safe-wrappers-gen-rust\src\assertions" | Out-Null
Copy-Item -Path "src\assertions\*" -Destination "crates\safe-wrappers-gen-rust\src\assertions" -Recurse -Force

Write-Host "  Copying testing/ to safe-wrappers-gen-rust..." -ForegroundColor Gray
if (Test-Path "crates\safe-wrappers-gen-rust\src\testing") {
    Remove-Item "crates\safe-wrappers-gen-rust\src\testing" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\safe-wrappers-gen-rust\src\testing" | Out-Null
Copy-Item -Path "src\testing\*" -Destination "crates\safe-wrappers-gen-rust\src\testing" -Recurse -Force

Write-Host "  Copying tooling/ to safe-wrappers-gen-rust..." -ForegroundColor Gray
if (Test-Path "crates\safe-wrappers-gen-rust\src\tooling") {
    Remove-Item "crates\safe-wrappers-gen-rust\src\tooling" -Recurse -Force
}
New-Item -ItemType Directory -Path "crates\safe-wrappers-gen-rust\src\tooling" | Out-Null
Copy-Item -Path "src\tooling\*" -Destination "crates\safe-wrappers-gen-rust\src\tooling" -Recurse -Force

Write-Host "✓ All modules copied" -ForegroundColor Green

Write-Host ""
Write-Host "[4/7] Updating imports in ffi-analysis..." -ForegroundColor Yellow
$ffiAnalysisFiles = Get-ChildItem -Path "crates\ffi-analysis\src" -Filter "*.rs" -Recurse
$count = 0
foreach ($file in $ffiAnalysisFiles) {
    $content = Get-Content -Path $file.FullName -Raw
    $originalContent = $content
    
    # Update FFI references to use c_header_analyzer
    $content = $content -replace 'use crate::ffi::([^;]+);', 'use c_header_analyzer::$1;'
    
    # Keep internal crate references
    # (analyzer and enrichment modules stay as crate::)
    
    if ($content -ne $originalContent) {
        Set-Content -Path $file.FullName -Value $content -NoNewline
        $count++
    }
}
Write-Host "  Updated $count files" -ForegroundColor Gray
Write-Host "✓ ffi-analysis imports updated" -ForegroundColor Green

Write-Host ""
Write-Host "[5/7] Updating imports in ffi-bindings-gen-rust..." -ForegroundColor Yellow
$ffiBindingsFiles = Get-ChildItem -Path "crates\ffi-bindings-gen-rust\src" -Filter "*.rs" -Recurse
$count = 0
foreach ($file in $ffiBindingsFiles) {
    $content = Get-Content -Path $file.FullName -Raw
    $originalContent = $content
    
    # Update enrichment references to use ffi_analysis
    $content = $content -replace 'use crate::enrichment::([^;]+);', 'use ffi_analysis::enrichment::$1;'
    
    # Keep ffi module references as crate::ffi
    
    if ($content -ne $originalContent) {
        Set-Content -Path $file.FullName -Value $content -NoNewline
        $count++
    }
}
Write-Host "  Updated $count files" -ForegroundColor Gray
Write-Host "✓ ffi-bindings-gen-rust imports updated" -ForegroundColor Green

Write-Host ""
Write-Host "[6/7] Updating imports in safe-wrappers-gen-rust..." -ForegroundColor Yellow
$safeWrappersFiles = Get-ChildItem -Path "crates\safe-wrappers-gen-rust\src" -Filter "*.rs" -Recurse
$count = 0
foreach ($file in $safeWrappersFiles) {
    $content = Get-Content -Path $file.FullName -Raw
    $originalContent = $content
    
    # Update analyzer references to use ffi_analysis
    $content = $content -replace 'use crate::analyzer::([^;]+);', 'use ffi_analysis::analyzer::$1;'
    
    # Update enrichment references to use ffi_analysis
    $content = $content -replace 'use crate::enrichment::([^;]+);', 'use ffi_analysis::enrichment::$1;'
    
    # Update ffi references to use c_header_analyzer
    $content = $content -replace 'use crate::ffi::([^;]+);', 'use c_header_analyzer::$1;'
    
    # Keep generator, assertions, testing, tooling as crate::
    
    if ($content -ne $originalContent) {
        Set-Content -Path $file.FullName -Value $content -NoNewline
        $count++
    }
}
Write-Host "  Updated $count files" -ForegroundColor Gray
Write-Host "✓ safe-wrappers-gen-rust imports updated" -ForegroundColor Green

Write-Host ""
Write-Host "[7/7] Fixing discovery module references..." -ForegroundColor Yellow

# Comment out discovery imports in ffi-analysis
$contextFile = "crates\ffi-analysis\src\enrichment\context.rs"
if (Test-Path $contextFile) {
    $content = Get-Content -Path $contextFile -Raw
    
    # Comment out discovery import
    $content = $content -replace '(use crate::discovery::[^;]+;)', '// TODO: Move discovery to ffi-analysis`n// $1'
    
    # Comment out changelog_parser and changelog_entries fields if not already commented
    $content = $content -replace '(\s+)(pub changelog_parser: ChangelogParser,)', '$1// TODO: Move discovery to ffi-analysis`n$1// $2'
    $content = $content -replace '(\s+)(pub changelog_entries: Vec<ChangelogEntry>,)', '$1// $2'
    
    Set-Content -Path $contextFile -Value $content -NoNewline
    Write-Host "  Commented out discovery references in context.rs" -ForegroundColor Gray
}

# Comment out changelog_entries in AnalysisResult
$analyzerModFile = "crates\ffi-analysis\src\analyzer\mod.rs"
if (Test-Path $analyzerModFile) {
    $content = Get-Content -Path $analyzerModFile -Raw
    
    # Comment out changelog_entries if not already
    $content = $content -replace '(\s+)(pub changelog_entries: Vec<[^>]+>,)', '$1// TODO: Move discovery to ffi-analysis`n$1// $2'
    
    Set-Content -Path $analyzerModFile -Value $content -NoNewline
    Write-Host "  Commented out changelog_entries in analyzer/mod.rs" -ForegroundColor Gray
}

Write-Host "✓ Discovery references handled" -ForegroundColor Green

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Migration Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "1. Run: cargo check --workspace" -ForegroundColor White
Write-Host "2. Fix any remaining compilation errors" -ForegroundColor White
Write-Host "3. Update main crate (src/lib.rs, src/main.rs) to use new crates" -ForegroundColor White
Write-Host "4. Remove old module declarations from src/" -ForegroundColor White
Write-Host ""
Write-Host "If you encounter issues, check:" -ForegroundColor Yellow
Write-Host "- Discovery module needs to be moved or removed" -ForegroundColor White
Write-Host "- LLM module might have dependencies that need resolving" -ForegroundColor White
Write-Host "- Cross-crate type references may need adjustment" -ForegroundColor White
Write-Host ""
