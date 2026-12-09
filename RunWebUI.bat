@echo off
rem ============================================================
rem  DeepFaceLab 4.1 - WebUI mode
rem
rem  和 RunGUI.bat 的区别：
rem    RunGUI.bat    打开一个 GUI 窗口（Electron 外壳）。关掉窗口 = 后端跟着退出。
rem    RunWebUI.bat  只在**这个终端**里跑服务，不打开窗口。服务地址会打印在
rem                  下面，浏览器交互全靠它。关掉终端 = 服务停止。
rem
rem  为什么要分两种：GUI 模式要的是「一个应用」，双击就能用；WebUI 模式要的是
rem  「一个能远程访问/能挂后台的服务」，不需要窗口壳。两者对后端生命周期的要求
rem  正好相反 —— GUI 退出要连服务一起收，WebUI 退出终端才收。
rem ============================================================
setlocal
cd /d "%~dp0"

rem 后端解释器：优先合并后的单一环境，其次旧的双环境布局
set "PY=%CD%\runtime\unified\python.exe"
if not exist "%PY%" set "PY=%CD%\runtime\server\Scripts\python.exe"
if not exist "%PY%" set "PY=%CD%\runtime\engine\python.exe"

if not exist "%PY%" goto no_python
if not exist "%CD%\app\serve.py" goto no_serve

echo ============================================================
echo   DeepFaceLab 4.1 - WebUI
echo   服务启动后会自动打开浏览器；地址也会打印在下面。
echo   这个窗口不要关 —— 关掉它就等于停掉服务。
echo ============================================================
echo.

rem ⚠️ 注意：serve.py 启动时会做一次 _startup_sweep，把不在自己名下的
rem    「遗留训练进程」清掉。所以**不要**在 GUI 正训练时再开这个 WebUI 窗口，
rem    那会把 GUI 那边的训练杀掉（实测踩过）。要并存请先停掉 GUI 里的训练。
rem
rem --webui  标记模式（serve.py 据此打印使用提示、不开 GUI）
rem --open   启动完自己开浏览器
rem --port   固定 8760，方便记住 / 局域网转发；被占会自动换一个
"%PY%" "%CD%\app\serve.py" --webui --open --port 8760

echo.
echo [INFO] 服务已退出。
pause
exit /b 0

:no_python
echo [ERROR] 找不到 Python 运行时。
echo.
echo   期望路径（任一）：
echo     runtime\unified\python.exe
echo     runtime\server\Scripts\python.exe
echo     runtime\engine\python.exe
echo.
pause
exit /b 1

:no_serve
echo [ERROR] 找不到 app\serve.py。
echo   请确认这个 .bat 放在项目根目录（和 app\ 同级）。
pause
exit /b 1