@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do set "PreviousCodePage=%%P"
chcp 65001 >nul
set "Workspace=%~dp0PCB-Studio"
if not exist "%Workspace%\AGENTS.md" goto :missing
pushd "%LOCALAPPDATA%" || goto :manual
if exist "%LOCALAPPDATA%\Programs\OpenAI\Codex\bin\codex.exe" (
  "%LOCALAPPDATA%\Programs\OpenAI\Codex\bin\codex.exe" app "%Workspace%"
) else (
  call codex app "%Workspace%"
)
set "Status=%ERRORLEVEL%"
popd
if "%Status%"=="0" goto :done
:manual
echo 请在 Codex 桌面版中打开以下文件夹并新建对话。
echo "%Workspace%"
goto :failed
:missing
echo 找不到制板项目。请将安装包完整解压，并保留解压目录。
:failed
pause
:done
if defined PreviousCodePage chcp %PreviousCodePage% >nul
endlocal
