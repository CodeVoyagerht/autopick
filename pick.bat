@echo off
rem autopick CLI entry: passes all args to python -m autopick
rem usage:
rem   pick.bat "D:\photos"
rem   pick.bat "D:\photos" --out "D:\photos_pick" --top 30
rem   pick.bat "D:\photos" --desc "outdoor lawn kids" --ai auto
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=C:\Users\life2\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if exist "%PY%" (
    "%PY%" -m autopick %*
) else (
    py -3 -m autopick %*
)

rem Propagate the real exit code (0 = ok, 2 = no images / bad path, 1 = failure).
rem Without this, cmd always ends with 0 and scripts cannot detect failure.
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%
