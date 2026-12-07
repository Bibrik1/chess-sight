@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%~dp0.venv\Lib\site-packages"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"

if exist "%PYTHON%" goto run
where py >nul 2>nul
if not errorlevel 1 (
    py -3.11 "%~dp0tools\learn_piece_set.py" %*
    goto end
)
echo.
echo Python 3.11 not found. Install it or edit learn_pieces.bat and set PYTHON.
echo.
pause
goto end

:run
"%PYTHON%" "%~dp0tools\learn_piece_set.py" %*
if errorlevel 1 pause

:end
endlocal
