@echo off
setlocal EnableExtensions
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
set "STRATA_NO_PAUSE=1"
set "STRATA_EXIT=0"
cd /d "%~dp0"
if errorlevel 1 goto :failed

where py >nul 2>nul || (
  echo ERROR: Python 3.10 or newer is required.
  echo Download it from https://www.python.org/downloads/windows/
  set "STRATA_EXIT=1"
  goto :finish
)

py -3 -m venv .venv
if errorlevel 1 goto :failed
"%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
"%~dp0.venv\Scripts\python.exe" -m pip install -r requirements-runtime.txt
if errorlevel 1 goto :failed

echo.
echo Runtime environment is ready.
echo Qwen4    RUN-QWEN4-PASCAL.bat "D:\path\to\UD-IQ2_XXS"
echo Qwen3.6  START-OPTIMIZED-PASCAL.bat "D:\path\to\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
goto :finish

:failed
set "STRATA_EXIT=%errorlevel%"

:finish
echo [%~nx0] Exit code: %STRATA_EXIT%
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %STRATA_EXIT%
