@echo off
cd /d "%~dp0"

set PY=py
where py >nul 2>&1 || set PY=python

%PY% -c "import numpy, scipy, pedalboard, sounddevice, soundfile" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages, please wait...
    %PY% -m pip install numpy scipy pedalboard sounddevice soundfile
)

if "%~1"=="" (
    %PY% bassok_gui.py
) else (
    %PY% bassok_gui.py "%~1"
)
if errorlevel 1 pause
