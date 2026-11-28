@echo off
rem Weekly full audit on the development PC (Task Scheduler \Sensei\AuditWeekly, Sunday 11:00).
rem Runs on local data only; commits and pushes nothing. Output: %SENSEI_HOME%\logs\audit_YYYYMMDD.log
setlocal
set "SENSEI_HOME=E:\sensei"
if not exist "%SENSEI_HOME%\" (
  echo %SENSEI_HOME% not found; nothing run 1>&2
  exit /b 2
)
set "MLFLOW_DISABLE_AGENT_HINT=1"
cd /d "%~dp0.."
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set "D=%%i"
set "LOG=%SENSEI_HOME%\logs\audit_%D%.log"
set "PY=.venv\Scripts\python.exe"
set RC=0
echo === audit %D% === > "%LOG%"
echo %D%> audit\out\scheduled.flag
"%PY%" -u audit\recompute.py --n 5 >> "%LOG%" 2>&1 || set RC=1
"%PY%" -u audit\calendar_check.py >> "%LOG%" 2>&1 || set RC=1
"%PY%" -u audit\leak_tests.py >> "%LOG%" 2>&1 || set RC=1
"%PY%" -u audit\dsr_report.py >> "%LOG%" 2>&1 || set RC=1
"%PY%" -u audit\build_report.py >> "%LOG%" 2>&1 || set RC=1
echo exit %RC% >> "%LOG%"
exit /b %RC%
