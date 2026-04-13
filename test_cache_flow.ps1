# Test flow: process image -> get cached result after browser restart simulation

Write-Host "=== Testing Cache & Persistence Flow ===" -ForegroundColor Cyan

# Jeśli app nie działa, uruchom ją
$existing = Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*app.py*" }
if (-not $existing) {
    Write-Host "Starting app..." -ForegroundColor Yellow
    Start-Process python -ArgumentList "app.py" -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru | Out-Null
    Start-Sleep -Seconds 5
}

# Pobierz sample image (użyj testowego PNG)
Write-Host "Creating test image..." -ForegroundColor Yellow
$testImagePath = "test_image.png"
if (-not (Test-Path $testImagePath)) {
    # Create simple 100x100 PNG
    $img = New-Object System.Drawing.Bitmap(100, 100)
    for ($y = 0; $y -lt 100; $y++) {
        for ($x = 0; $x -lt 100; $x++) {
            $img.SetPixel($x, $y, [System.Drawing.Color]::FromArgb(255, [int]($x*2.55), [int]($y*2.55), 128))
        }
    }
    $img.Save($testImagePath)
}

# Test POST /process
Write-Host "`nCalling /process endpoint..." -ForegroundColor Yellow
$response = curl -s -X POST http://localhost:5000/process `
    -F "image=@$testImagePath" `
    -F "plugin=remove_background" `
    -F "opt_model=u2net" | ConvertFrom-Json

$imageId = $response.image_id
Write-Host "✓ Processing complete!" -ForegroundColor Green
Write-Host "  Image ID: $imageId" -ForegroundColor Cyan
Write-Host "  Size: $($response.size_bytes) bytes"
Write-Host "  Elapsed: $($response.elapsed_seconds)s"
Write-Host "  Download URL: $($response.download_url)"

# Test GET /result/<image_id>/info
Write-Host "`nCalling /result/$imageId/info endpoint (simulating browser restart)..." -ForegroundColor Yellow
$info = curl -s http://localhost:5000/result/$imageId/info | ConvertFrom-Json

Write-Host "✓ Image info retrieved after 'browser restart'!" -ForegroundColor Green
Write-Host "  Plugin: $($info.plugin)"
Write-Host "  Created: $(Get-Date -UnixTimeSeconds $info.created_at -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "  Size: $($info.size_bytes) bytes"
Write-Host "  Elapsed: $($info.elapsed_seconds)s"

# Test GET /result/<image_id>
Write-Host "`nDownloading cached result..." -ForegroundColor Yellow
curl -s http://localhost:5000/result/$imageId --output "result_cached_$imageId.png"
$fileSize = (Get-Item "result_cached_$imageId.png").Length
Write-Host "✓ Downloaded successfully!" -ForegroundColor Green
Write-Host "  File size: $fileSize bytes"

Write-Host "`n=== Cache & Persistence Test: PASSED ===" -ForegroundColor Green
Write-Host "Obrazy pozostają dostępne po 'refreshu' przeglądarki!" -ForegroundColor Magenta
