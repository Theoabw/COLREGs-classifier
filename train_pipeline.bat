@echo off
REM Wrapper to run the generation and training pipeline.
call run_pipeline_docker.bat --skip-eval %*
