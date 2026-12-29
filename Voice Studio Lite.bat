@echo off
setlocal DisableDelayedExpansion
if not exist "%~dp0.runtime\python\python.exe" (
    echo Missing bundled Python. Extract the entire Voice Studio Lite archive first.
    if /i not "%~1"=="--check" pause
    exit /b 1
)
"%~dp0.runtime\python\python.exe" -I -B -X utf8 "%~dp0bootstrap.py" %*
set "result=%errorlevel%"
if not "%result%"=="0" if /i not "%~1"=="--check" pause
exit /b %result%
