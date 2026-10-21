@echo off
cd /d "%~dp0"
echo Starting LabelLens Full Stack...
start "LabelLens Backend (FastAPI)" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir src --port 8000"
start "LabelLens Frontend (Vite)" cmd /k "cd frontend && set NODE_OPTIONS=--max-old-space-size=4096 && npm run dev"
echo Backend running on http://localhost:8000
echo Frontend running on http://localhost:5173
ping 127.0.0.1 -n 3 >nul
start http://localhost:5173

