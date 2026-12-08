@echo off
REM One-command local start (Windows): creates .venv, installs, starts on http://localhost:8000
cd /d %~dp0
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install -q --upgrade pip
pip install -q -r requirements.txt
if not exist .env copy .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
