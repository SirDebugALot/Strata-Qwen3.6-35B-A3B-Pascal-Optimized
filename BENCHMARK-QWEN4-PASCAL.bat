@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
rem Only this outer launcher should pause, including after setup failures.
set "STRATA_NO_PAUSE=1"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "RC=0"
pushd "%~dp0"
if errorlevel 1 goto :push_error
if not exist "build-sm61-unified\strata-engine.exe" (
  echo ERROR: Missing engine. Extract the complete benchmark ZIP first.
  set "RC=2"
  goto :finish
)
echo Strata Qwen4 35B-A3B UD-IQ3_S benchmark for Pascal
echo Existing UD-IQ3_S shards are verified and reused. Allow 32 GiB for a new download.
echo If your files are elsewhere, use --model-dir "D:\Models\UD-IQ3_S".
echo Close other GPU workloads. Results are stored locally. Nothing is uploaded.
set "BENCH_PY=python-runtime\python.exe"
if exist "%BENCH_PY%" goto :run
set "BENCH_PY=.venv\Scripts\python.exe"
if not exist ".venv\Scripts\python.exe" goto :setup
".venv\Scripts\python.exe" -c "import jinja2, regex, markupsafe"
if not errorlevel 1 goto :run
:setup
call SETUP-RUNTIME.bat
if errorlevel 1 goto :failed
:run
if /I "%~1"=="--help" goto :benchmark
"%BENCH_PY%" -X utf8 -u tools\prepare_qwen4_benchmark_runtime.py
if errorlevel 1 goto :failed
:benchmark
"%BENCH_PY%" -X utf8 -u tools\bench_qwen4_portable.py %*
set "RC=%errorlevel%"
goto :finish
:failed
set "RC=%errorlevel%"
goto :finish
:push_error
set "RC=%errorlevel%"
goto :end
:finish
popd
:end
echo.
echo [BENCHMARK-QWEN4-PASCAL.bat] Exit code: %RC%
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %RC%
