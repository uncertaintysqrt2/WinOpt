@echo off
REM WinOpt launcher. No arguments = interactive menu.
REM Examples:
REM   start-winopt.bat list
REM   start-winopt.bat recommend "models\my-model.gguf" --bat
REM   start-winopt.bat bench "models\my-model.gguf" --tune --save-bat
REM   start-winopt.bat setup
setlocal
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"

REM Optional: set WINOPT_PYTHON to a python.exe if Python is not on PATH.
set "PY="
if defined WINOPT_PYTHON if exist "%WINOPT_PYTHON%" set "PY=%WINOPT_PYTHON%"

if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 (
    py -3 -m winopt %*
    set "RC=%ERRORLEVEL%"
    goto :done
  )
)
if not defined PY (
  where python >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  where python3 >nul 2>&1
  if not errorlevel 1 set "PY=python3"
)
if not defined PY if exist "C:\Python314\python.exe" set "PY=C:\Python314\python.exe"
if not defined PY (
  echo Python was not found.
  echo Install Python 3.10 or later from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup.
  echo Or set WINOPT_PYTHON to the full path of python.exe.
  set "RC=1"
  goto :done
)

"%PY%" -m winopt %*
set "RC=%ERRORLEVEL%"

:done
if "%~1"=="" pause
exit /b %RC%
