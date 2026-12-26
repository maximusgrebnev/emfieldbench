<#
.SYNOPSIS
    Build portable Windows x64 AntFieldBench executables (.exe single-file and .zip folder).
.DESCRIPTION
    Creates zero-install portable Windows binaries with PyInstaller. User settings,
    custom presets, and Matplotlib font cache are stored next to AntFieldBench.exe
    inside AntFieldBench_Data\ (no installer, no registry writes).
    Note: CuPy/CUDA is excluded by default to keep bundles lean.
    Set -HostCuda for a small portable bundle (~+45 MB) with CuPy that uses
    the host's installed NVIDIA CUDA 12 Toolkit (and prompts to install it on
    startup if an NVIDIA GPU is detected without CUDA 12).
    Set -BundleCuda for an offline self-contained bundle with CUDA 12.9 DLLs
    and headers (only an NVIDIA driver is needed on the target host).
.PARAMETER Mode
    "both" (default), "onefile" (single .exe), or "onedir" (fast-launch portable .zip).
.PARAMETER SkipTests
    Skip running pytest before packaging.
.PARAMETER HostCuda
    Include CuPy (~45 MB) without CUDA toolkit DLLs; uses host NVIDIA CUDA 12 Toolkit.
.PARAMETER BundleCuda
    Include CuPy/CUDA and build-only CUDA 12.9 toolkit wheels in the frozen bundle.
#>
[CmdletBinding()]
param(
    [ValidateSet("both", "onefile", "onedir")]
    [string]$Mode = "both",
    [switch]$SkipTests,
    [switch]$HostCuda,
    [switch]$BundleCuda
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

Write-Host "=== AntFieldBench Portable Windows Build ===" -ForegroundColor Cyan
Write-Host "Repo root : $RepoRoot"
Write-Host "Mode      : $Mode"

# 1. Pick Python environment (prefer uv)
$IncludeCupy = [bool]($BundleCuda -or $HostCuda)
$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if ($UseUv) {
    Write-Host "[1/4] Syncing dependencies with uv..." -ForegroundColor Yellow
    if ($IncludeCupy) {
        uv sync --group dev --group packaging --extra gui --extra gpu
    } else {
        uv sync --group dev --group packaging --extra gui
    }
    $PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
} else {
    $VenvDir = Join-Path $RepoRoot ".venv-win"
    $PyExe = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path $PyExe)) {
        Write-Host "[1/4] Creating virtual environment in $VenvDir..." -ForegroundColor Yellow
        python -m venv $VenvDir
    }
    Write-Host "[1/4] Installing AntFieldBench + GUI + PyInstaller..." -ForegroundColor Yellow
    & $PyExe -m pip install --upgrade pip
    $Extras = if ($IncludeCupy) { "gui,gpu" } else { "gui" }
    & $PyExe -m pip install -e ".[$Extras]" pyinstaller pytest
}

# CUDA toolkit wheels are a build-only input to the PyInstaller spec. They are
# installed with --target (not into the application venv) and ignored by git.
$Cuda12Root = Join-Path $RepoRoot ".build\cuda12"
if ($BundleCuda) {
    Write-Host "[1/4] Installing build-only CUDA 12.9 toolkit wheels..." -ForegroundColor Yellow
    if (Test-Path $Cuda12Root) {
        Remove-Item $Cuda12Root -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $Cuda12Root | Out-Null
    $CudaToolkitSpec = "cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==12.9.2.0"
    if ($UseUv) {
        uv pip install --python $PyExe --target $Cuda12Root $CudaToolkitSpec
    } else {
        & $PyExe -m pip install --target $Cuda12Root $CudaToolkitSpec
    }
    if ($LASTEXITCODE -ne 0) { throw "CUDA 12 toolkit wheel installation failed." }
    if (-not (Test-Path (Join-Path $Cuda12Root "nvidia\cuda_runtime\include\cuda_runtime.h"))) {
        throw "CUDA 12 runtime headers were not installed under $Cuda12Root"
    }
    $env:ANTFIELDBENCH_CUDA12_ROOT = $Cuda12Root
    Write-Host "CUDA 12 root : $Cuda12Root" -ForegroundColor Green
} else {
    Remove-Item Env:ANTFIELDBENCH_CUDA12_ROOT -ErrorAction SilentlyContinue
}

if ($BundleCuda) {
    $env:ANTFIELDBENCH_BUNDLE_CUDA = "1"
    Remove-Item Env:ANTFIELDBENCH_HOST_CUDA -ErrorAction SilentlyContinue
} elseif ($HostCuda) {
    Remove-Item Env:ANTFIELDBENCH_BUNDLE_CUDA -ErrorAction SilentlyContinue
    $env:ANTFIELDBENCH_HOST_CUDA = "1"
} else {
    Remove-Item Env:ANTFIELDBENCH_BUNDLE_CUDA -ErrorAction SilentlyContinue
    Remove-Item Env:ANTFIELDBENCH_HOST_CUDA -ErrorAction SilentlyContinue
}

$Version = (& $PyExe -c "import antfieldbench; print(antfieldbench.__version__)").Trim()
Write-Host "Package version: v$Version" -ForegroundColor Green

$IconPath = Join-Path $RepoRoot "src\antfieldbench\ui\assets\antfieldbench_icon.ico"
if (-not (Test-Path $IconPath)) {
    Write-Host "Generating missing icon assets..." -ForegroundColor Yellow
    $env:QT_QPA_PLATFORM = "offscreen"
    & $PyExe (Join-Path $RepoRoot "packaging\generate_icons.py")
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
}
if (-not (Test-Path $IconPath)) { throw "Windows icon not found: $IconPath" }
Write-Host "App icon       : $IconPath" -ForegroundColor Green

# Optional AFB-12 Rust native solver library (when cargo is present on PATH)
if (Get-Command cargo -ErrorAction SilentlyContinue) {
    Write-Host "Building optional native Rust solver kernels..." -ForegroundColor Yellow
    & $PyExe (Join-Path $RepoRoot "scripts\build_native_rust.py")
}

# 2. Optional test gate
if (-not $SkipTests) {
    Write-Host "[2/4] Running portable runtime & packaging smoke tests..." -ForegroundColor Yellow
    $env:QT_QPA_PLATFORM = "offscreen"
    & $PyExe -m pytest tests/test_runtime_portable.py tests/test_m8h_packaging.py -q
    Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
}

$DistDir = Join-Path $RepoRoot "dist"
$ReleaseDir = Join-Path $DistDir "release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

# 3. Build single-file portable .exe
if ($Mode -eq "both" -or $Mode -eq "onefile") {
    Write-Host "[3/4] Building single-file portable EXE..." -ForegroundColor Yellow
    $env:ANTFIELDBENCH_BUNDLE_MODE = "onefile"
    $env:ANTFIELDBENCH_EXE_NAME = "AntFieldBench-Portable-v$Version-win64"
    & $PyExe -m PyInstaller --clean --noconfirm (Join-Path $RepoRoot "packaging\antfieldbench_win_portable.spec")

    $BuiltExe = Join-Path $DistDir "$($env:ANTFIELDBENCH_EXE_NAME).exe"
    if (-not (Test-Path $BuiltExe)) { throw "Expected EXE not found: $BuiltExe" }
    Copy-Item $BuiltExe $ReleaseDir -Force
    Write-Host "Built single-file EXE: $BuiltExe" -ForegroundColor Green
}

# 4. Build fast-launch portable folder + .zip (zero extraction delay)
if ($Mode -eq "both" -or $Mode -eq "onedir") {
    Write-Host "[4/4] Building fast-launch portable folder (.zip)..." -ForegroundColor Yellow
    $env:ANTFIELDBENCH_BUNDLE_MODE = "onedir"
    $env:ANTFIELDBENCH_EXE_NAME = "AntFieldBench"
    & $PyExe -m PyInstaller --clean --noconfirm (Join-Path $RepoRoot "packaging\antfieldbench_win_portable.spec")

    $BundleDir = Join-Path $DistDir "AntFieldBench"
    if (-not (Test-Path (Join-Path $BundleDir "AntFieldBench.exe"))) {
        throw "Expected onedir AntFieldBench.exe not found in $BundleDir"
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $BundleDir "AntFieldBench_Data") | Out-Null

    $ZipPath = Join-Path $ReleaseDir "AntFieldBench-Portable-v$Version-win64.zip"
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    Compress-Archive -Path $BundleDir -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "Built portable ZIP: $ZipPath" -ForegroundColor Green
}

# Generate SHA-256 checksums for all release artifacts
$SumFile = Join-Path $ReleaseDir "SHA256SUMS-windows.txt"
Get-ChildItem $ReleaseDir -File | Where-Object { $_.Name -notlike "SHA256SUMS*" } | ForEach-Object {
    $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $($_.Name)"
} | Set-Content -Encoding UTF8 $SumFile

Write-Host "`n=== Build Complete ===" -ForegroundColor Cyan
Get-ChildItem $ReleaseDir | Format-Table Name, @{Label="Size (MB)"; Expression={[math]::Round($_.Length / 1MB, 2)}}
Write-Host "Checksums saved to: $SumFile"
