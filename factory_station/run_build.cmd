@echo off
rem Regenerates factory_station.xml from the size dictionaries at the top of build_scene.py
setlocal
set "HERE=%~dp0"
set "PY="

call :try "python"
call :try "%HERE%..\mujoco_project\miniconda3\envs\mujoco\python.exe"
call :try "%HERE%..\miniconda3\envs\mujoco\python.exe"
call :try "C:\Program Files\Python\Python313\python.exe"

if not defined PY goto :nopython
"%PY%" "%HERE%build_scene.py"
echo.
echo Scene regenerated: %HERE%factory_station.xml
pause
exit /b 0

:try
if defined PY exit /b 0
"%~1" -c "import mujoco" >nul 2>nul
if not errorlevel 1 set "PY=%~1"
exit /b 0

:nopython
echo.
echo [ERROR] No Python with mujoco found.
echo   Option 1: pip install mujoco numpy imageio
echo   Option 2: keep this folder next to mujoco_project to reuse its conda env
echo.
pause
exit /b 1
