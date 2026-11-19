@echo off
rem autopick one-click launcher.
rem Drag a folder onto this file, or double-click to pick a folder in a dialog.
rem Optional args after the folder, e.g.  --top 20  --min-score 65  --out "D:\out"
chcp 65001 >nul
setlocal
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

set "PY=C:\Users\life2\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if exist "%PY%" (
    "%PY%" "%~dp0tool\oneclick.py" %*
) else (
    py -3 "%~dp0tool\oneclick.py" %*
)

rem Propagate the real exit code so callers can detect failures.
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%
