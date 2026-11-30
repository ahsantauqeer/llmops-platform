@echo off
REM Starts the LLMOps gateway on http://127.0.0.1:8100
REM Usage: run.bat            (local only)
REM        run.bat --public   (listen on 0.0.0.0 so Docker Prometheus can scrape it)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Run the setup steps in README.md first.
  exit /b 1
)
if not exist ".env" (
  echo .env not found. Copy .env.example to .env and set LLMOPS_ADMIN_API_KEY.
  exit /b 1
)
set HOST=127.0.0.1
if "%1"=="--public" set HOST=0.0.0.0
".venv\Scripts\python.exe" -m uvicorn app.main:app --host %HOST% --port 8100
