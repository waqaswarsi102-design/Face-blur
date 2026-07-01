@echo off
title Face Blur Studio
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON=py
) else (
    set PYTHON=python
)

rem opencv-python conflicts with opencv-contrib-python — always remove it first
call :fix_opencv

rem Install / update dependencies on first run
%PYTHON% -c "import customtkinter" >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing required packages...
    %PYTHON% -m pip install -r requirements.txt
    call :fix_opencv
)

rem Verify CSRT tracker is available
%PYTHON% -c "import cv2; ok=hasattr(cv2,'TrackerCSRT') or (hasattr(cv2,'legacy') and hasattr(cv2.legacy,'TrackerCSRT_create')); exit(0 if ok else 1)" >nul 2>&1
if %errorlevel% neq 0 (
    echo CSRT tracker still missing — reinstalling OpenCV contrib...
    call :fix_opencv
    %PYTHON% -m pip install --force-reinstall "opencv-contrib-python>=4.9.0"
)

%PYTHON% main.py

if %errorlevel% neq 0 (
    echo.
    echo Failed to start Face Blur Studio.
    echo Make sure Python 3.10+ is installed.
    echo.
    pause
)
goto :eof

:fix_opencv
%PYTHON% -m pip uninstall opencv-python opencv-python-headless -y >nul 2>&1
%PYTHON% -m pip show opencv-contrib-python >nul 2>&1
if %errorlevel% neq 0 (
    %PYTHON% -m pip install "opencv-contrib-python>=4.9.0"
)
goto :eof
