@echo off
cd /d "%~dp0"
echo Starting LabelLens Full Stack...
start "LabelLens Backend (FastAPI)" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir src --port 8000"
start "LabelLens Frontend (Vite)" cmd /k "cd frontend && npm run dev"
echo Backend running on http://localhost:8000
echo Frontend running on http://localhost:5173
timeout /t 2 /nobreak >nul
start http://localhost:5173

