@echo off
cd /d C:\WindowService\package-installer

:: Activate virtual environment
call venv\Scripts\activate

:: Start server in background (no window)
start "" python run_server.py

exit