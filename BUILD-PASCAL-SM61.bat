@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
set "STRATA_NO_PAUSE=1"
set "STRATA_EXIT=0"
cd /d "%~dp0"
if errorlevel 1 goto :failed

set "LLAMA_DIR=%~dp0third_party\llama.cpp"
set "BUILD_DIR=%~dp0build-sm61-unified"
set "LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d"
rem --unified is accepted for scripts written before the one-engine build.
if not "%~2"=="" goto :usage
if "%~1"=="" goto :tools
if /i "%~1"=="--unified" goto :tools
:usage
  echo Usage: %~nx0 [--unified]
  set "STRATA_EXIT=2"
  goto :finish

:tools
set "NVCC="
set "NINJA="
set "CMAKE="
where cmake >nul 2>nul || (echo ERROR: CMake is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
where ninja >nul 2>nul || (echo ERROR: Ninja is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
where nvcc >nul 2>nul || (echo ERROR: CUDA Toolkit 12.x with nvcc is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
for /f "delims=" %%I in ('where nvcc') do if not defined NVCC set "NVCC=%%I"
for /f "delims=" %%I in ('where ninja') do if not defined NINJA set "NINJA=%%I"
for /f "delims=" %%I in ('where cmake') do if not defined CMAKE set "CMAKE=%%I"
for %%I in ("%NVCC%\..\..") do set "CUDA_ROOT=%%~fI"

where cl >nul 2>nul
if not errorlevel 1 goto :compiler_ready
rem The source installer may already have located a CUDA-compatible toolset.
if defined STRATA_VCVARS_X64 (
  call "%STRATA_VCVARS_X64%"
  if errorlevel 1 goto :failed
  goto :compiler_ready
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo ERROR: Visual Studio 2022 Build Tools with Desktop C++ is required.
  set "STRATA_EXIT=1"
  goto :finish
)
set "VSROOT="
for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
if not defined VSROOT (
  echo ERROR: Visual Studio C++ tools were not found.
  set "STRATA_EXIT=1"
  goto :finish
)
call "%VSROOT%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 goto :failed

:compiler_ready

rem Allow offline builds from an already extracted copy of the pinned source.
if defined SG_LLAMA_DIR (
  for %%I in ("%SG_LLAMA_DIR%") do set "LLAMA_DIR=%%~fI"
  goto :configure
)
rem setup_qwen36.py can install the pinned archive in this same directory.
if not exist "%LLAMA_DIR%\.git" if exist "%~dp0third_party\llama.cpp-%LLAMA_COMMIT:~0,7%.zip" if exist "%LLAMA_DIR%\ggml\src\ggml-cuda\mmq.cuh" goto :configure
where git >nul 2>nul || (echo ERROR: Git is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
if not exist "%LLAMA_DIR%\.git" (
  echo Fetching pinned llama.cpp source...
  git -c core.longpaths=true clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "%LLAMA_DIR%"
  if errorlevel 1 goto :failed
)

git -C "%LLAMA_DIR%" config core.longpaths true
if errorlevel 1 goto :failed
git -C "%LLAMA_DIR%" cat-file -e "%LLAMA_COMMIT%^{commit}" >nul 2>nul
if errorlevel 1 (
  git -C "%LLAMA_DIR%" fetch --depth 1 origin "%LLAMA_COMMIT%"
  if errorlevel 1 goto :failed
)
git -C "%LLAMA_DIR%" checkout --detach "%LLAMA_COMMIT%"
if errorlevel 1 goto :failed

:configure
if not exist "%LLAMA_DIR%\ggml\src\ggml-cuda\mmq.cuh" (
  echo ERROR: Expected llama.cpp %LLAMA_COMMIT% sources in "%LLAMA_DIR%".
  set "STRATA_EXIT=1"
  goto :finish
)
"%CMAKE%" -S "%~dp0engines\strata" -B "%BUILD_DIR%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TRY_COMPILE_CONFIGURATION=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DCMAKE_CUDA_COMPILER="%NVCC%" ^
  -DCUDAToolkit_ROOT="%CUDA_ROOT%" ^
  -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
  -DSTRATA_LLAMA_CPP_SOURCE_DIR:PATH="" ^
  -DSG_LLAMA_DIR="%LLAMA_DIR%"
if errorlevel 1 goto :failed
"%CMAKE%" --build "%BUILD_DIR%" --target strata-engine --parallel 3
if errorlevel 1 goto :failed
echo.
echo Built Qwen3.6 and Qwen4 engine: "%BUILD_DIR%\strata-engine.exe"
goto :finish

:failed
set "STRATA_EXIT=%errorlevel%"

:finish
echo [%~nx0] Exit code: %STRATA_EXIT%
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %STRATA_EXIT%
