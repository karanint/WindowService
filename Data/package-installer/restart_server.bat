@echo off
call stop_server.bat
timeout /t 2 >nul
call start_server.bat