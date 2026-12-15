@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
if not exist ".eval\Scripts\python.exe" (
    echo 请先运行 00 准备评测环境。
    pause
    exit /b 1
)
".eval\Scripts\python.exe" -u tools/control.py recheck
set "rc=%errorlevel%"
if not "%rc%"=="0" echo 本次操作未完成，错误码 %rc%。
pause
exit /b %rc%
