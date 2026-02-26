@echo off
REM Mood Detection - Easy Launch Script for Windows
REM This script automatically installs dependencies and runs the mood detection

setlocal enabledelayedexpansion

echo.
echo ========================================
echo    MOOD DETECTION SYSTEM
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo.
    echo Please:
    echo 1. Download Python 3.10+ from https://www.python.org/downloads/
    echo 2. During installation, CHECK "Add Python to PATH"
    echo 3. Restart your computer
    echo 4. Run this script again
    echo.
    pause
    exit /b 1
)

echo [OK] Python is installed

REM Check if pip is available
pip --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] pip is not available
    pause
    exit /b 1
)

REM Check dependencies
echo.
echo Checking dependencies...
pip show tensorflow >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing required packages...
    echo This may take 5-15 minutes...
    echo.
    call pip install -r requirements.txt -q
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed
)

REM Run the mood detection
echo.
echo Starting Mood Detection...
echo.
python run_mood_detection.py
if errorlevel 1 (
    echo.
    echo [ERROR] Script failed
    pause
    exit /b 1
)

echo.
echo [OK] Mood Detection completed!
pause
