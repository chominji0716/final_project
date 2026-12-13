@echo off
rem SHADOW WORD - double-click to start the server and open the browser.
cd /d "%~dp0"
set PY=
where python >nul 2>nul && python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set PY=python
if not defined PY (
  where py >nul 2>nul && py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set PY=py -3
)
if not defined PY (
  echo Python 3.10 or newer is required.
  echo Install it from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)
start "" http://localhost:8000
%PY% src\server.py
pause
