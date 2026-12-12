@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "STRATA_PAUSE_AT_END=1"
if "%STRATA_NO_PAUSE%"=="1" set "STRATA_PAUSE_AT_END=0"
set "STRATA_NO_PAUSE=1"
set "STRATA_EXIT=0"
cd /d "%~dp0"

set "LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d"
if defined SG_LLAMA_DIR (
  set "LLAMA_DIR=%SG_LLAMA_DIR%"
  set "EXTERNAL_LLAMA=1"
) else (
  set "LLAMA_DIR=%~dp0third_party\llama.cpp"
  set "EXTERNAL_LLAMA=0"
)
if not defined SG_BUILD_DIR set "SG_BUILD_DIR=%~dp0build-gemma4-sm61"

where git >nul 2>nul || (echo ERROR: Git is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
where cmake >nul 2>nul || (echo ERROR: CMake is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
where ninja >nul 2>nul || (echo ERROR: Ninja is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
where nvcc >nul 2>nul || (echo ERROR: CUDA Toolkit 12.x with nvcc is required on PATH.& set "STRATA_EXIT=1"& goto :finish)
for /f "delims=" %%I in ('where nvcc') do if not defined NVCC set "NVCC=%%I"
for /f "delims=" %%I in ('where ninja') do if not defined NINJA set "NINJA=%%I"
for %%I in ("!NVCC!\..\..") do set "CUDA_ROOT=%%~fI"

where cl >nul 2>nul
if errorlevel 1 (
  set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  if not exist "!VSWHERE!" (
    echo ERROR: Visual Studio 2022 Build Tools with Desktop C++ is required.
    set "STRATA_EXIT=1"
    goto :finish
  )
  for /f "usebackq tokens=*" %%I in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
  if not defined VSROOT (echo ERROR: Visual Studio C++ tools were not found.& set "STRATA_EXIT=1"& goto :finish)
  call "!VSROOT!\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
  if errorlevel 1 goto :failed
)

if not exist "!LLAMA_DIR!\.git" (
  if "!EXTERNAL_LLAMA!"=="1" (
    echo ERROR: SG_LLAMA_DIR is not a llama.cpp Git checkout: !LLAMA_DIR!
    set "STRATA_EXIT=1"
    goto :finish
  )
  echo Fetching pinned llama.cpp source...
  git -c core.longpaths=true clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "!LLAMA_DIR!"
  if errorlevel 1 goto :failed
)

if "!EXTERNAL_LLAMA!"=="0" (
  git -C "!LLAMA_DIR!" config core.longpaths true
  git -C "!LLAMA_DIR!" fetch --depth 1 origin "!LLAMA_COMMIT!"
  if errorlevel 1 goto :failed
  git -C "!LLAMA_DIR!" checkout --detach "!LLAMA_COMMIT!"
  if errorlevel 1 goto :failed
) else (
  for /f %%I in ('git -C "!LLAMA_DIR!" rev-parse HEAD') do set "LLAMA_HEAD=%%I"
  if /i not "!LLAMA_HEAD!"=="!LLAMA_COMMIT!" (
    echo ERROR: SG_LLAMA_DIR is at !LLAMA_HEAD!, expected !LLAMA_COMMIT!.
    set "STRATA_EXIT=1"
    goto :finish
  )
)

cmake -S "%~dp0engines\gemma4" -B "!SG_BUILD_DIR!" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded ^
  -DCMAKE_TRY_COMPILE_CONFIGURATION=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=61 ^
  -DCMAKE_CUDA_COMPILER="!NVCC!" ^
  -DCUDAToolkit_ROOT="!CUDA_ROOT!" ^
  -DCMAKE_MAKE_PROGRAM="!NINJA!" ^
  -DSG_PORTABLE=ON ^
  -DSG_LLAMA_DIR="!LLAMA_DIR!"
if errorlevel 1 goto :failed

cmake --build "!SG_BUILD_DIR!" --target strata-gemma4 --parallel 4
if errorlevel 1 goto :failed

echo.
echo Built: !SG_BUILD_DIR!\strata-gemma4.exe
goto :finish

:failed
set "STRATA_EXIT=%errorlevel%"

:finish
if "%STRATA_PAUSE_AT_END%"=="1" pause
exit /b %STRATA_EXIT%
