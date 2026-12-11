@echo off
setlocal
set "HERE=%~dp0"
set "PY="
set "CAND=%HERE%..\mujoco_project\miniconda3\envs\mujoco\python.exe"

python -c "import mujoco" >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY if exist "%CAND%" "%CAND%" -c "import mujoco" >nul 2>nul
if not defined PY if not errorlevel 1 if exist "%CAND%" set "PY=%CAND%"
if not defined PY goto :nopython
goto :run
:run
"%PY%" "%HERE%build_scene.py"
echo.
echo Scene regenerated: %HERE%factory_station.xml
pause
exit /b 0

:nopython
echo.
echo [ERROR] No Python with mujoco found.
echo   Option 1: pip install mujoco numpy imageio
echo   Option 2: keep this folder next to mujoco_project to reuse its conda env
echo.
pause
exit /b 1
