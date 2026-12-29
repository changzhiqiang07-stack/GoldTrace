@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do set "PreviousCodePage=%%P"
chcp 65001 >nul
set "ROOT=%~dp0"
set "VENV_PY=%LOCALAPPDATA%\GoldTrace\venv\Scripts\python.exe"
set "RUNTIME=%ROOT%plugins\goldtrace\runtime.py"
set "LAUNCH=%ROOT%plugins\goldtrace\studio\launch_studio.py"
if /i "%~1"=="--install-codex" goto :codex
if not exist "%LAUNCH%" (
  echo 找不到 GoldTrace 工作室文件，请完整解压 ZIP 后再运行。
  goto :fail
)
if exist "%VENV_PY%" (
  "%VENV_PY%" -B -c "import uvicorn, fastapi, gradio_client, cv2, vtracer, shapely, pydantic, skimage, httpx, onnxruntime" >nul 2>&1
  if errorlevel 1 goto :setup
  goto :launch
)
:setup
echo [GoldTrace] 首次运行正在准备本机环境，请稍候...
python.exe -I -B -X utf8 "%RUNTIME%" --setup
if errorlevel 1 (
  echo 环境准备失败。请确认已安装 Python 3.10 或更新版本，并勾选 Add Python to PATH。
  goto :fail
)
:launch
"%VENV_PY%" -B -X utf8 "%LAUNCH%" %*
set "Status=%ERRORLEVEL%"
if not "%Status%"=="0" goto :fail
goto :done
:codex
python.exe -I -B -X utf8 "%ROOT%install.py"
set "Status=%ERRORLEVEL%"
if not "%Status%"=="0" goto :fail
goto :done
:fail
pause
:done
if defined PreviousCodePage chcp %PreviousCodePage% >nul
endlocal
