@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%~dp0.venv\Lib\site-packages"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PYTHONW=%LOCALAPPDATA%\Programs\Python\Python311\pythonw.exe"
if exist "%PYTHONW%" (
    start "" "%PYTHONW%" -m chess_sight
) else (
    call "%~dp0run.bat"
)
endlocal
