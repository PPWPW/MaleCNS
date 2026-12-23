@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 goto failed

if defined PYTHONPATH (
    set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%CD%\src"
)

if not defined MALECNS_PYTHON (
    if exist ".venv\python.exe" (
        set "MALECNS_PYTHON=%CD%\.venv\python.exe"
    ) else if exist ".venv\Scripts\python.exe" (
        set "MALECNS_PYTHON=%CD%\.venv\Scripts\python.exe"
    ) else (
        set "MALECNS_PYTHON=python"
    )
)

"%MALECNS_PYTHON%" -X utf8 -m malecns_cube app --device auto %*
set "MALECNS_DEMO_EXIT=%ERRORLEVEL%"
popd
if "%MALECNS_DEMO_EXIT%"=="0" exit /b 0

:failed
echo.
echo MaleCNS could not start. See the error above.
pause
exit /b 1
