@echo off
chcp 65001 >nul
cd /d %~dp0
set PYTHONPATH=%~dp0py_deps;F:\Python_UserBase\Python314\site-packages
start "" http://127.0.0.1:8010/
python web_server.py --host 0.0.0.0 --port 8010
pause
