@echo off
title Full Python Setup (3.10 + venv + requirements)

echo =====================================
echo   Python 3.10 Full Environment Setup
echo =====================================

:: Check if python is available
where python >nul 2>nul
IF %ERRORLEVEL% EQU 0 (
    echo Python is already available.
) ELSE (
    echo Python not found. Installing Python 3.10...

    powershell -Command "Invoke-WebRequest -Uri https://www.python.org/ftp/python/3.10.11/python-3.10.11-amd64.exe -OutFile python_installer.exe"

    start /wait python_installer.exe /quiet InstallAllUsers=1 PrependPath=1 Include_test=0

    echo Python installation completed.
)

:: Try again to detect python
where python >nul 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python still not found in PATH.
    echo Please restart terminal or install manually.
    pause
    exit /b
)

:: Create virtual environment
echo Creating virtual environment...
python -m venv venv

:: Activate virtual environment
call venv\Scripts\activate


:: Install requirements
echo Installing requirements...
python -m pip install -r requirements.txt

echo =====================================
echo   Setup Completed Successfully!
echo =====================================

echo To activate later, run:
echo venv\Scripts\activate

pause