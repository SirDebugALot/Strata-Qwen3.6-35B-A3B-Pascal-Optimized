@echo off
rem First-run server setup. Later launches reuse the selected model and GPU.
rem START-HERE.bat --setup changes settings. Only automation sets STRATA_NO_PAUSE=1.
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
set "STRATA_NO_PAUSE=1"
title Strata Pascal - setup and start
pushd "%~dp0"
set "STRATA_EXIT=%errorlevel%"
if not "%STRATA_EXIT%"=="0" goto :report
if exist "python-runtime\python.exe" goto :portable
if exist ".venv\Scripts\python.exe" goto run

call :findpy
if defined PY goto venv
echo.
echo  Python 3.10 or newer is not installed. Installing Python 3.12 for your user account ...
where winget >nul 2>nul
if errorlevel 1 goto pyorg
winget install -e --id Python.Python.3.12 --scope user --silent --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity
call :findpy
if defined PY goto venv
:pyorg
echo  Downloading the Python installer from python.org ...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe -OutFile \"$env:TEMP\strata-python-setup.exe\""
set "STRATA_EXIT=%errorlevel%"
if not "%STRATA_EXIT%"=="0" goto :python_error
"%TEMP%\strata-python-setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
set "STRATA_EXIT=%errorlevel%"
call :findpy
if defined PY goto venv
:python_error
if "%STRATA_EXIT%"=="0" set "STRATA_EXIT=1"
echo.
echo  Python could not be installed automatically.
echo  Install 64-bit Python 3.12 from https://www.python.org/downloads/ ("Add python.exe to PATH"),
echo  then double-click START-HERE.bat again.
goto :finish

:venv
rem a private environment inside this folder, so nothing is installed into the system Python
%PY% -m venv .venv
set "STRATA_EXIT=%errorlevel%"
if not "%STRATA_EXIT%"=="0" goto :venv_error
if exist ".venv\Scripts\python.exe" goto run
set "STRATA_EXIT=1"
:venv_error
echo  Could not create the Python environment in .venv
goto :finish

:run
".venv\Scripts\python.exe" tools\start_here.py %*
set "STRATA_EXIT=%errorlevel%"
goto :finish

:portable
"python-runtime\python.exe" -X utf8 -u tools\start_here.py %*
set "STRATA_EXIT=%errorlevel%"

:finish
popd
:report
echo.
echo [%~nx0] Exit code: %STRATA_EXIT%
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %STRATA_EXIT%

:findpy
rem the py launcher first, then python on PATH (not the Microsoft Store stub), then the usual per-user folders
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY=py -3"
  goto :eof
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 (
  set "PY=python"
  goto :eof
)
for %%V in (313 312 311 310) do if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" (
  set "PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe""
  goto :eof
)
goto :eof
