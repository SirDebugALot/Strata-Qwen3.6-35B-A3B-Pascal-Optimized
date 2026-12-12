@echo off
setlocal EnableExtensions
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
set "STRATA_NO_PAUSE=1"
cd /d "%~dp0"

if "%~1"=="" (
  echo Usage: %~nx0 "D:\path\to\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf" [options]
  echo Example: %~nx0 "D:\models\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf" --port 8080
  set "STRATA_EXIT=2"
  goto :finish
)

if not exist "%~dp0.venv\Scripts\python.exe" (
  echo ERROR: .venv is missing.
  echo Run: py -3 -m venv .venv
  echo Then: .venv\Scripts\python.exe -m pip install -r requirements.txt
  set "STRATA_EXIT=1"
  goto :finish
)

"%~dp0.venv\Scripts\python.exe" "%~dp0tools\run_qwen36_pascal_optimized.py" %*
set "STRATA_EXIT=%errorlevel%"

:finish
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %STRATA_EXIT%
