@echo off
rem Daily price-target forward test (Windows Task Scheduler, weekdays 16:30 IST).
rem   1. scripts\ingest.py               refresh prices (refuses today's bar before 15:45 IST)
rem   2. scripts\targets_forward.py log  log today's published targets (refuses before 16:00 IST)
rem   3. scripts\targets_forward.py score
rem   4. Fridays: scripts\targets_weekly.py
rem Output: %SENSEI_LOGS%\forward_YYYYMMDD.log. Logging is skipped when ingest fails,
rem so targets are never logged from stale or partial prices.
setlocal
rem SENSEI_HOME is pinned here, not taken from the user environment: forward
rem logs must only ever be written to E:\sensei. Refuse to run if E: is missing
rem rather than fall back to another drive.
set "SENSEI_HOME=E:\sensei"
if not exist "%SENSEI_HOME%\" (
  echo %SENSEI_HOME% not found; nothing run 1>&2
  exit /b 2
)
set "SENSEI_LOGS=%SENSEI_HOME%\logs"
cd /d "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%SENSEI_LOGS%" mkdir "%SENSEI_LOGS%"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set "STAMP=%%i"
for /f %%i in ('powershell -NoProfile -Command "(Get-Date).DayOfWeek"') do set "DOW=%%i"
set "LOG=%SENSEI_LOGS%\forward_%STAMP%.log"

echo ==== %DATE% %TIME% ingest >> "%LOG%"
"%PY%" scripts\ingest.py >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ==== ingest failed [exit %ERRORLEVEL%]; forward log NOT written today >> "%LOG%"
  exit /b 1
)
echo ==== %DATE% %TIME% targets_forward log >> "%LOG%"
"%PY%" scripts\targets_forward.py log >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo ==== %DATE% %TIME% targets_forward score >> "%LOG%"
"%PY%" scripts\targets_forward.py score >> "%LOG%" 2>&1
if /i "%DOW%"=="Friday" (
  echo ==== %DATE% %TIME% targets_weekly >> "%LOG%"
  "%PY%" scripts\targets_weekly.py >> "%LOG%" 2>&1
)
echo ==== %DATE% %TIME% done [log exit %RC%] >> "%LOG%"
exit /b %RC%
