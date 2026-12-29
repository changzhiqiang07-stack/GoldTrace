@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do set "PreviousCodePage=%%P"
chcp 65001 >nul
set "OpenOption="
if /i "%~1"=="--no-open" set "OpenOption=--no-open"
python.exe -I -B -X utf8 "%~dp0install.py" %OpenOption%
set "InstallResult=%ERRORLEVEL%"
if not "%InstallResult%"=="0" echo 安装未完成。请确认已安装 Python 3.10 或更新版本并勾选 Add Python to PATH，详见安装说明.md。
if defined PreviousCodePage chcp %PreviousCodePage% >nul
if not defined OpenOption pause
exit /b %InstallResult%
