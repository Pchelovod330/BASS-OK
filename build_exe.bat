@echo off
cd /d "%~dp0"

set PY=py
where py >nul 2>&1 || set PY=python

echo [1/2] Installing packages (first time takes a few minutes)...
%PY% -m pip install --upgrade pip
%PY% -m pip install numpy scipy pedalboard sounddevice soundfile pyinstaller
if errorlevel 1 goto fail

set ICON=
if exist bass-ok.ico set ICON=--icon bass-ok.ico

echo [2/2] Building Bass-ok.exe ...
%PY% -m PyInstaller --noconfirm --clean --onefile --noconsole %ICON% --name Bass-ok --collect-all pedalboard --collect-all sounddevice --collect-all soundfile bassok_gui.py
if errorlevel 1 goto fail

echo.
echo Done! Your program: dist\Bass-ok.exe
echo You can copy Bass-ok.exe anywhere.
pause
exit /b 0

:fail
echo.
echo Build failed. Take a screenshot of this window and send it.
pause
exit /b 1
