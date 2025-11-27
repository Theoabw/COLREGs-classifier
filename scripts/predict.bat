@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "ROOT_DIR=%SCRIPT_DIR%.."

if "%~1"=="" (
    echo Usage: predict.bat ^<path_to_wav_file^> [options]
    exit /b 1
)

set "INPUT_FILE=%~f1"
set "INPUT_DIR=%~dp1"
set "INPUT_NAME=%~nx1"
shift

REM Remove trailing backslash from INPUT_DIR if present (for Docker mount)
if "%INPUT_DIR:~-1%"=="\" set "INPUT_DIR=%INPUT_DIR:~0,-1%"

set "IMAGE_NAME=%COLREGS_IMAGE_NAME%"
if "%IMAGE_NAME%"=="" set "IMAGE_NAME=kongsberg_entry"

REM Check if image exists, build if not
docker image inspect %IMAGE_NAME% >nul 2>nul
if errorlevel 1 (
    echo Image %IMAGE_NAME% not found. Building...
    call "%SCRIPT_DIR%run_pipeline_docker.bat" --build --skip-generation --skip-training --skip-eval
)

echo Predicting on: %INPUT_NAME%
pushd "%ROOT_DIR%" >nul
docker run --rm -it ^
  -v "%INPUT_DIR%:/input" ^
  -v "%CD%/model_artifacts:/app/model_artifacts" ^
  -v "%CD%/visualizations:/visualizations" ^
  -v "%CD%/src:/app/src" ^
  --shm-size=8g ^
  %IMAGE_NAME% ^
  "/input/%INPUT_NAME%" --save-cam-dir /visualizations %*
popd >nul
