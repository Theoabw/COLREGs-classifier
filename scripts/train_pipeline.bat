@echo off
REM Wrapper to run the generation and training pipeline.
set "SCRIPT_DIR=%~dp0"
call "%SCRIPT_DIR%run_pipeline_docker.bat" --skip-eval %*
