<#
.SYNOPSIS
    Turnkey Windows + NVIDIA CUDA verification, parity, packaging, and benchmark runbook.
.DESCRIPTION
    Run from the AntFieldBench repository root on a Windows desktop with an
    NVIDIA CUDA GPU (e.g. RTX 4090):
        .\scripts\verify_win_cuda.ps1 -Quick
.PARAMETER Quick
    Use compact benchmark ladder (N = 45, 201, 501).
.PARAMETER SkipInstall
    Skip uv/pip dependency installation.
.PARAMETER LaunchGui
    Launch the AntFieldBench desktop GUI after verification succeeds.
.PARAMETER Bundle
    Build portable Windows bundles via packaging\build_windows_portable.ps1.
#>
[CmdletBinding()]
param(
    [switch]$Quick,
    [switch]$SkipInstall,
    [switch]$LaunchGui,
    [switch]$Bundle
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== AntFieldBench Windows + CUDA Verification ===" -ForegroundColor Cyan
Write-Host "Repo root: $RepoRoot"

# 1. Inspect NVIDIA driver / GPU
Write-Host "`n[1/7] Checking NVIDIA driver (nvidia-smi)..." -ForegroundColor Yellow
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    nvidia-smi | Select-String "CUDA Version" | Select-Object -First 1
} else {
    Write-Warning "nvidia-smi not found in PATH — verify NVIDIA GPU drivers are installed."
}

# 2. Sync Python environment with GUI + CUDA extras
$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if (-not $SkipInstall) {
    Write-Host "`n[2/7] Installing dependencies (dev + gui + gpu)..." -ForegroundColor Yellow
    if ($UseUv) {
        uv sync --group dev --extra gui --extra gpu
        $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    } else {
        $VenvDir = Join-Path $RepoRoot ".venv"
        $PyExe = Join-Path $VenvDir "Scripts\python.exe"
        if (-not (Test-Path $PyExe)) {
            python -m venv $VenvDir
        }
        & $PyExe -m pip install --upgrade pip
        & $PyExe -m pip install -e ".[gui,gpu]" pytest ruff
    }
} else {
    $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $PyExe)) { $PyExe = "python" }
    Write-Host "`n[2/7] Skipping install (using $PyExe)" -ForegroundColor Yellow
}

# 3. Verify CuPy + CUDA 12 runtime DLL loading
Write-Host "`n[3/7] Checking CuPy & CUDA 12 runtime DLLs..." -ForegroundColor Yellow
$DllCheck = & $PyExe -c "
try:
    import cupy as cp
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = props['name'].decode('utf-8', 'replace')
    print(f'OK: {name} | CuPy {cp.__version__} | CC {dev.compute_capability}')
except Exception as exc:
    print(f'ERR: {type(exc).__name__}: {exc}')
    raise SystemExit(1)
"
Write-Host $DllCheck
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "CUDA 12 runtime DLLs could not be loaded by CuPy on Windows." -ForegroundColor Red
    Write-Host "Install either:" -ForegroundColor Yellow
    Write-Host "  1) NVIDIA CUDA Toolkit 12.x (sets CUDA_PATH automatically), OR"
    Write-Host "  2) PyPI runtime wheels into this venv:"
    Write-Host "     uv pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cusolver-cu12 nvidia-cuda-nvrtc-cu12"
    throw "CuPy / CUDA runtime check failed."
}

# 4. Run device report check + live M3 parity tests
Write-Host "`n[4/7] Running cuda_bench.py --check-only and tests/test_m3_gpu_dense.py..." -ForegroundColor Yellow
& $PyExe scripts/cuda_bench.py --check-only
if ($LASTEXITCODE -ne 0) { throw "cuda_bench.py --check-only failed." }
& $PyExe -m pytest tests/test_m3_gpu_dense.py -v
if ($LASTEXITCODE -ne 0) { throw "Live CUDA parity tests failed." }

# 5. Cross-platform packaging smoke + offscreen GUI smoke
Write-Host "`n[5/7] Running packaging & offscreen GUI smoke tests..." -ForegroundColor Yellow
$env:ANTFIELDBENCH_PACKAGING = "1"
& $PyExe -m pytest tests/test_m8h_packaging.py -q
$PkgRc = $LASTEXITCODE
Remove-Item Env:ANTFIELDBENCH_PACKAGING -ErrorAction SilentlyContinue
if ($PkgRc -ne 0) { throw "Packaging smoke test failed." }

$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = Join-Path $env:WINDIR "Fonts"
$env:MPLBACKEND = "Agg"
& $PyExe -m pytest tests/test_gui.py tests/test_gpu_metal_and_ui_stage1.py tests/test_context_help_and_docs.py -q
$GuiRc = $LASTEXITCODE
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
Remove-Item Env:QT_QPA_FONTDIR -ErrorAction SilentlyContinue
Remove-Item Env:MPLBACKEND -ErrorAction SilentlyContinue
if ($GuiRc -ne 0) { throw "Offscreen GUI smoke tests failed." }

# 6. Run CUDA scaling benchmark and save report
Write-Host "`n[6/7] Running CUDA N-scaling benchmark..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "dist") | Out-Null
$ReportPath = Join-Path $RepoRoot "dist\cuda_report_win.json"
$BenchArgs = @("scripts/cuda_bench.py", "--out-json", $ReportPath)
if ($Quick) { $BenchArgs += "--quick" }
& $PyExe @BenchArgs
if ($LASTEXITCODE -ne 0) { throw "CUDA benchmark failed." }
Write-Host "Saved JSON report: $ReportPath" -ForegroundColor Green

# 7. Optional bundle / GUI launch
Write-Host "`n[7/7] Optional follow-up actions..." -ForegroundColor Yellow
if ($Bundle) {
    Write-Host "Building portable Windows bundles..." -ForegroundColor Cyan
    & (Join-Path $RepoRoot "packaging\build_windows_portable.ps1") -Mode both
}
if ($LaunchGui) {
    Write-Host "Launching AntFieldBench GUI..." -ForegroundColor Cyan
    & $PyExe -m antfieldbench.cli gui
}

Write-Host "`n=== All Windows + CUDA checks completed ===" -ForegroundColor Green
