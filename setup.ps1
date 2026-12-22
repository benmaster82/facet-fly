# facet setup for Windows: the Python environment, the fly (FlyVis pretrained models) and d1-2B.
# Run from the repository folder:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Pithos itself is downloaded separately (README, step 4).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Python environment (Python 3.12 from python.org, or the py launcher)
if (-not (Test-Path .venv)) {
    py -3.12 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. The fly: FlyVis's pretrained network 0 as a sparse matrix, models\flyvis.npz. Making it takes PyTorch and
#    FlyVis, in an environment of their own under .cache, which can be deleted afterwards.
New-Item -ItemType Directory -Force models | Out-Null
if (-not (Test-Path models\flyvis.npz)) {
    $env:FLYVIS_ROOT_DIR = Join-Path $PSScriptRoot ".cache\flyvis"
    if (-not (Test-Path .cache\convert)) { py -3.12 -m venv .cache\convert }
    .\.cache\convert\Scripts\python.exe -m pip install -r requirements-convert.txt
    if (-not (Test-Path "$env:FLYVIS_ROOT_DIR\results\flow\0000\000\best_chkpt")) {
        .\.cache\convert\Scripts\flyvis.exe download-pretrained --skip_large_files
    }
    .\.cache\convert\Scripts\python.exe convert_fly.py
    if (-not (Test-Path models\flyvis.npz)) { throw "the fly's network was not converted: see the messages above" }
}

# 3. d1-2B for Pithos: the 4-bit model and its vision projector, 1.5 GB (license LFM1.0)
$base = "https://huggingface.co/LiquidAI/d1-2B-GGUF/resolve/4a181094d1b6addfaa3a0956f78e7ab2aa406a0c"
$files = @{
    "d1-2B-Q4_K_M.gguf"     = "ADCA5789AD30AE6027E8E936749BB9F19673097492AB26FA1C5B69643CA50B4B"
    "mmproj-d1-2B-F16.gguf" = "C54D0C0CC66C7E5B6B516204CAB556E41D1DA9E9CD970245A57D7B509AF68AB3"
}
foreach ($name in $files.Keys) {
    $path = "models\$name"
    if (-not (Test-Path $path)) {
        curl.exe -L -C - -o $path "$base/$name"
    }
    $hash = (Get-FileHash $path -Algorithm SHA256).Hash
    if ($hash -ne $files[$name]) { throw "$name has SHA-256 $hash, expected $($files[$name])" }
    Write-Host "$name OK"
}

Write-Host "Done. Next: get Pithos (README, step 4), then  .\.venv\Scripts\python.exe facet.py"
