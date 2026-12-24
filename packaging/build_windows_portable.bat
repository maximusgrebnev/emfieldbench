@echo off
setlocal
REM Double-clickable Windows wrapper for AntFieldBench portable build (Apache-2.0).
REM Pattern adapted from FilterBench packaging/build_windows_portable.bat.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows_portable.ps1" %*
if errorlevel 1 (
    echo.
    echo AntFieldBench Windows portable build FAILED.
    pause
    exit /b 1
)
echo.
echo AntFieldBench Windows portable build SUCCEEDED. Output is in dist\release\
pause
