@echo off
setlocal
REM Double-clickable Windows wrapper for EMFieldBench portable build (Apache-2.0).
REM Build portable Windows x64 EMFieldBench bundles.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows_portable.ps1" %*
if errorlevel 1 (
    echo.
    echo EMFieldBench Windows portable build FAILED.
    pause
    exit /b 1
)
echo.
echo EMFieldBench Windows portable build SUCCEEDED. Output is in dist\release\
pause
