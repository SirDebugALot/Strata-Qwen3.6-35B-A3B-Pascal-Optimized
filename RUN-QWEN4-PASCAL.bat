@echo off
setlocal EnableExtensions
set "STRATA_EXIT=0"
set "PYTHONUTF8=1"

if not exist "%~dp0.venv\Scripts\python.exe" (
  echo ERROR: .venv is missing. Run SETUP-RUNTIME.bat first.
  set "STRATA_EXIT=2"
  goto :finish
)
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\run_qwen4_pascal.py" %*
set "STRATA_EXIT=%errorlevel%"

:finish
echo [%~nx0] Exit code: %STRATA_EXIT%
if not "%STRATA_NO_PAUSE%"=="1" pause
exit /b %STRATA_EXIT%
