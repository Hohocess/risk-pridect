@echo off
cd /d "%~dp0"
if "%1"=="" (
  echo 用法: run_cli.bat 视频路径 [输出mp4]
  pause
  exit /b
)
python main.py -i "%~1" -o "%~2"
pause