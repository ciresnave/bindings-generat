param(
    [string]$FixturesFile = "./scripts/fixtures.json",
    [string]$TargetDir = "./crates/library_inspector/tests/fixtures",
    [switch]$Force
)

# Simple fixture installer: reads a JSON array of fixtures with { name, url, checksum, license }
# and downloads them into the target directory, verifying sha256 checksums when provided.

if (-not (Test-Path $FixturesFile)) {
    Write-Host "No fixtures file found at $FixturesFile. Create one from scripts/fixtures.example.json and fill in approved URLs." -ForegroundColor Yellow
    exit 0
}

$json = Get-Content $FixturesFile -Raw | ConvertFrom-Json

if (-not (Test-Path $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir | Out-Null
}

foreach ($f in $json) {
    $name = $f.name
    $url = $f.url
    $checksum = $f.checksum
    $license = $f.license
    if (-not $name -or -not $url) {
        Write-Host "Fixture entry missing name or url, skipping" -ForegroundColor Yellow
        continue
    }

    $outPath = Join-Path $TargetDir $name
    if ((Test-Path $outPath) -and (-not $Force)) {
        Write-Host "Fixture $name already exists, use -Force to re-download" -ForegroundColor Cyan
        continue
    }

    Write-Host "Downloading $name from $url..."
    try {
        $wc = New-Object System.Net.WebClient
        $wc.DownloadFile($url, $outPath)
    } catch {
        Write-Host "Failed to download $url : $_" -ForegroundColor Red
        continue
    }

    if ($checksum) {
        $sha256 = Get-FileHash -Algorithm SHA256 -Path $outPath | Select-Object -ExpandProperty Hash
        if ($sha256.ToLower() -ne $checksum.ToLower()) {
            Write-Host "Checksum mismatch for $name (expected $checksum, got $sha256)" -ForegroundColor Red
            Remove-Item $outPath -ErrorAction SilentlyContinue
            continue
        }
    }

    if ($license) {
        $licPath = Join-Path $TargetDir ("$name.license.txt")
        $license | Out-File -FilePath $licPath -Encoding utf8
    }

    Write-Host "Saved fixture: $outPath"
}

Write-Host "Fixtures installation complete." -ForegroundColor Green
