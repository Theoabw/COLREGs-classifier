@echo off
REM Run the full COLREGS pipeline inside Docker on Windows (Command Prompt / PowerShell).

setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "ROOT_DIR=%SCRIPT_DIR%.."

set "IMAGE_NAME=%COLREGS_IMAGE_NAME%"
if "%IMAGE_NAME%"=="" set "IMAGE_NAME=kongsberg_entry"
set "BASE_IMAGE=%COLREGS_BASE_IMAGE%"
set "PLATFORM=%COLREGS_DOCKER_PLATFORM%"
set BUILD_IMAGE=0
set GPU_FLAG=
set GPU_READY=0
set "BUILD_PLATFORM_ARG="
set "RUN_PLATFORM_ARG="
set "BUILD_BASE_ARG="

if "%~1"=="--build" (
  set BUILD_IMAGE=1
  shift
)

where docker >nul 2>nul
if errorlevel 1 (
  echo Docker is not installed or not on PATH.
  exit /b 1
)

if not "%BASE_IMAGE%"=="" (
  set "BUILD_BASE_ARG=--build-arg BASE_IMAGE=%BASE_IMAGE%"
)
if not "%PLATFORM%"=="" (
  set "BUILD_PLATFORM_ARG=--platform %PLATFORM%"
  set "RUN_PLATFORM_ARG=--platform %PLATFORM%"
)

if %BUILD_IMAGE%==1 goto :DoBuild
docker image inspect %IMAGE_NAME% >nul 2>nul
if errorlevel 1 (
  echo Image %IMAGE_NAME% not found. Building...
  goto :DoBuild
)
goto :SkipBuild

:DoBuild
echo Building Docker image (%IMAGE_NAME%)...
docker build %BUILD_PLATFORM_ARG% %BUILD_BASE_ARG% --build-arg USER_ID=1000 --build-arg GROUP_ID=1000 -t %IMAGE_NAME% "%ROOT_DIR%"
if errorlevel 1 (
  echo Docker build failed.
  exit /b 1
)

:SkipBuild

REM Detect GPU support: try --gpus, fall back to --runtime=nvidia
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
  docker run --help 2>nul | findstr /c:"--gpus" >nul
  if not errorlevel 1 (
    docker run --rm --gpus all --entrypoint true %IMAGE_NAME% >nul 2>nul
    if not errorlevel 1 (
      set GPU_FLAG=--gpus all
      set GPU_READY=1
    )
  )
  if "!GPU_READY!"=="0" (
    docker info 2>nul | findstr /c:"Runtimes:" | findstr /c:"nvidia" >nul
    if not errorlevel 1 (
      set GPU_FLAG=--runtime=nvidia
      set GPU_READY=1
    )
  )
  if "!GPU_READY!"=="0" (
    echo GPU detected but Docker lacks GPU support; continuing with CPU.
  )
)

pushd "%ROOT_DIR%" >nul
set "HOST_PWD=%CD%"

echo Running pipeline inside Docker (image: %IMAGE_NAME%)...
docker run --rm -it %GPU_FLAG% %RUN_PLATFORM_ARG% ^
  -v "%HOST_PWD%:/workspace" ^
  -w /workspace ^
  --shm-size=8g ^
  --entrypoint python ^
  %IMAGE_NAME% ^
  src/run_full_pipeline.py %*

set EXITCODE=%ERRORLEVEL%
popd >nul
echo(
echo Pipeline finished with exit code %EXITCODE%. Press any key to close...
pause >nul

endlocal
exit /b %EXITCODE%
