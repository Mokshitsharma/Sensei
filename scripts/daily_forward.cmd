@echo off
rem Daily price-target forward test (Windows Task Scheduler, weekdays 16:30 IST).
rem   1. scripts\ingest.py               refresh prices (refuses today's bar before 15:45 IST)
rem   2. scripts\targets_forward.py log  log today's published targets (refuses before 16:00 IST)
rem   3. scripts\targets_forward.py score
rem   3b. accuracy v2: NSE files + news refresh (earnings on Fridays), then
rem       scripts\acc_forward.py log / score (models from acc_run.py refit)
rem   3c. scripts\forecast_live.py score / precompute (Fridays: monitor)
rem   3d. scripts\collect_external.py daily (Fridays: benchmark)
rem   4. Fridays: scripts\targets_weekly.py
rem   5. scripts\precompute_signals.py horizon-model signals 1W..5Y (results\live\signals.json)
rem   6. scripts\export_web.py          app JSON (deploy\data v2 + v3) + verifier prices (deploy\prices)
rem   7. git: stage only those two folders, commit "data: <date>", push to
rem      private horizon-backtest (Render redeploys on push). No commit when
rem      nothing changed. A failed export, commit or push is logged and the
rem      script exits non-zero (4).
rem Output: %SENSEI_LOGS%\forward_YYYYMMDD.log. Logging is skipped when ingest fails,
rem so targets are never logged from stale or partial prices.
rem
rem   daily_forward.cmd dry   skip steps 1-4, run the export, show what would be
rem                           committed, test the push with --dry-run; commits
rem                           and pushes nothing.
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
set "REMOTE=private"
set "BRANCH=horizon-backtest"
set "DATA_PATHS=deploy/data deploy/prices"
set "DRY="
rem Fail fast instead of waiting on a credential prompt nobody sees.
set "GIT_TERMINAL_PROMPT=0"
if /i "%~1"=="dry" set "DRY=1"
cd /d "%~dp0.."
set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%SENSEI_LOGS%" mkdir "%SENSEI_LOGS%"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set "STAMP=%%i"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set "DAY=%%i"
for /f %%i in ('powershell -NoProfile -Command "(Get-Date).DayOfWeek"') do set "DOW=%%i"
set "LOG=%SENSEI_LOGS%\forward_%STAMP%.log"
if defined DRY (
  set "LOG=%SENSEI_LOGS%\forward_%STAMP%_dry.log"
  set "RC=0"
  goto publish
)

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
echo ==== %DATE% %TIME% accuracy-v2 inputs: NSE delivery / participants / F^&O, news >> "%LOG%"
for %%k in (mto part fo) do "%PY%" scripts\nse_fetch.py %%k >> "%LOG%" 2>&1
"%PY%" scripts\nse_fetch.py build >> "%LOG%" 2>&1
"%PY%" scripts\news_rss.py recent >> "%LOG%" 2>&1
rem Newest 4000 headlines a day (about 5 min); the old backlog drains over later days.
set "NEWS_SCORE_MAX=4000"
"%PY%" scripts\news_rss.py score >> "%LOG%" 2>&1
"%PY%" scripts\news_rss.py build >> "%LOG%" 2>&1
if /i "%DOW%"=="Friday" "%PY%" scripts\earnings_fetch.py >> "%LOG%" 2>&1
echo ==== %DATE% %TIME% acc_forward log + score >> "%LOG%"
"%PY%" scripts\acc_forward.py log >> "%LOG%" 2>&1
"%PY%" scripts\acc_forward.py score >> "%LOG%" 2>&1
echo ==== %DATE% %TIME% rank_forward: 6-month top-5 picks, once a month >> "%LOG%"
"%PY%" scripts\rank_forward.py log >> "%LOG%" 2>&1
"%PY%" scripts\rank_forward.py score >> "%LOG%" 2>&1
echo ==== %DATE% %TIME% forecast engine: score matured calls, then today's calls (refuses stale or partial bars) >> "%LOG%"
"%PY%" scripts\forecast_live.py score >> "%LOG%" 2>&1
"%PY%" scripts\forecast_live.py precompute >> "%LOG%" 2>&1
if errorlevel 1 echo ==== forecast precompute did not publish today >> "%LOG%"
if /i "%DOW%"=="Friday" "%PY%" scripts\forecast_live.py monitor >> "%LOG%" 2>&1
echo ==== %DATE% %TIME% external data: NSE bulk/block deals, enabled feeds (brain\SOURCES.md) >> "%LOG%"
"%PY%" scripts\collect_external.py daily >> "%LOG%" 2>&1
if /i "%DOW%"=="Friday" "%PY%" scripts\collect_external.py benchmark >> "%LOG%" 2>&1
if /i "%DOW%"=="Friday" (
  echo ==== %DATE% %TIME% targets_weekly >> "%LOG%"
  "%PY%" scripts\targets_weekly.py >> "%LOG%" 2>&1
)

echo ==== %DATE% %TIME% precompute_signals >> "%LOG%"
"%PY%" scripts\precompute_signals.py >> "%LOG%" 2>&1
if errorlevel 1 echo ==== precompute_signals failed; swing and long-term keep the previous signals >> "%LOG%"

:publish
echo ==== %DATE% %TIME% export_web >> "%LOG%"
"%PY%" scripts\export_web.py >> "%LOG%" 2>&1
if errorlevel 1 goto export_failed

for /f %%b in ('git rev-parse --abbrev-ref HEAD') do set "HEAD_BRANCH=%%b"
if /i not "%HEAD_BRANCH%"=="%BRANCH%" goto wrong_branch

echo ==== %DATE% %TIME% git add %DATA_PATHS% >> "%LOG%"
git add -- %DATA_PATHS% >> "%LOG%" 2>&1
if errorlevel 1 goto git_failed
git diff --cached --quiet -- %DATA_PATHS%
if not errorlevel 1 (
  echo ==== no data change; nothing committed >> "%LOG%"
  goto done
)
git diff --cached --stat -- %DATA_PATHS% >> "%LOG%" 2>&1
if defined DRY (
  echo ==== dry run: would commit "data: %DAY%" with the files above >> "%LOG%"
  git reset -q -- %DATA_PATHS% >> "%LOG%" 2>&1
  echo ==== dry run: git push --dry-run %REMOTE% %BRANCH% >> "%LOG%"
  git push --dry-run %REMOTE% %BRANCH% >> "%LOG%" 2>&1
  if errorlevel 1 goto push_failed
  goto done
)
rem Path-limited commit: anything else staged by hand is left out of it.
git commit -q -m "data: %DAY%" -- %DATA_PATHS% >> "%LOG%" 2>&1
if errorlevel 1 goto git_failed
echo ==== %DATE% %TIME% git push %REMOTE% %BRANCH% >> "%LOG%"
git push %REMOTE% %BRANCH% >> "%LOG%" 2>&1
if errorlevel 1 goto push_failed

:done
echo ==== %DATE% %TIME% done [log exit %RC%] >> "%LOG%"
exit /b %RC%

:export_failed
echo ==== export_web failed; app data NOT committed or pushed >> "%LOG%"
exit /b 4
:wrong_branch
echo ==== checked-out branch is %HEAD_BRANCH%, not %BRANCH%; app data NOT committed or pushed >> "%LOG%"
exit /b 4
:git_failed
echo ==== git add/commit failed; app data NOT pushed >> "%LOG%"
exit /b 4
:push_failed
echo ==== git push %REMOTE% %BRANCH% FAILED; commit stays local, push it by hand >> "%LOG%"
exit /b 4
