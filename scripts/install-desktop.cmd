@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install-desktop.ps1" %*
set "code=%errorlevel%"
echo.
pause
exit /b %code%
