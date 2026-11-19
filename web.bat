@echo off
chcp 65001 >nul
title autopick web
cd /d "%~dp0"

rem prefer local portable python, then DSH runtime, then PATH python
set "PY=%~dp0python\python.exe"
if exist "%PY%" goto run

set "PY=C:\Users\life2\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if exist "%PY%" goto run

set "PY=python"

:run
echo Python: %PY%
"%PY%" webapp\server.py %*
echo.
echo Server stopped. Press any key to close this window...
pause >nul
