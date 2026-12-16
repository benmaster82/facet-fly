# facet setup for Windows: the Python environment, the fly (FlyVis pretrained models) and d1-2B.
# Run from the repository folder:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Pithos itself is built separately (README, step 4).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Python environment (Python 3.12 from python.org, or the py launcher)
if (-not (Test-Path .venv)) {
    py -3.12 -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. The fly: FlyVis's 50 pretrained networks (facet uses network 0), about 0.8 GB unpacked
$env:FLYVIS_ROOT_DIR = Join-Path $PSScriptRoot ".cache\flyvis"
if (-not (Test-Path "$env:FLYVIS_ROOT_DIR\results\flow\0000\000\best_chkpt")) {
    .\.venv\Scripts\flyvis.exe download-pretrained --skip_large_files
}

# 3. d1-2B for Pithos: the 4-bit model and its vision projector, 1.5 GB (license LFM1.0)
New-Item -ItemType Directory -Force models | Out-Null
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

.\.venv\Scripts\python.exe -c "import torch; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
Write-Host "Done. Next: build Pithos (README, step 4), then  .\.venv\Scripts\python.exe facet.py"
