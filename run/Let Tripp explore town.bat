@echo off
setlocal
title Tripp in town
cd /d "%~dp0"

if not exist "explore_town.py" (
  echo Please unzip the whole folder first: right-click the zip, choose "Extract All",
  echo then start this file from the extracted folder.
  goto :stop
)

rem Everything this needs is kept in the "tools" folder. Delete the folder to uninstall.
set "UV_CACHE_DIR=%~dp0tools\cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0tools\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_LINK_MODE=copy"

if exist "tools\uv.exe" goto :run
echo First start: downloading what the simulator needs. This takes a few minutes.
if not exist "tools" mkdir "tools"
curl.exe -L --fail -o "tools\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 goto :offline
tar.exe -xf "tools\uv.zip" -C "tools"
if errorlevel 1 goto :offline
del "tools\uv.zip"

:run
echo Starting the simulator...
"tools\uv.exe" run --no-project --no-config --python 3.13 --with-requirements requirements-windows.txt explore_town.py %*
if not errorlevel 1 exit /b 0
echo.
echo The simulator stopped with the message above. Copy it when asking for help.
goto :stop

:offline
echo.
echo The download did not work. Check your internet connection and try again.

:stop
echo.
pause
