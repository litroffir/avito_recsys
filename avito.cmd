@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"

if exist ".venv\Scripts\python.exe" (
    set "exe=.venv\Scripts\python.exe"
) else (
    if exist "data\.packages\" set "PYTHONPATH=%CD%\data\.packages"
    set "exe=%LocalAppData%\Programs\Python\Python313\python.exe"
)

if exist "%exe%" (
    "%exe%" -u -m src.main %*
) else (
    py -3.13 -u -m src.main %*
)
exit /b %errorlevel%
