Write-Host "Starting LabelLens Backend & Frontend..." -ForegroundColor Cyan

# Start Backend
Start-Process powershell -ArgumentList "-NoExit", "-Command", "$Host.UI.RawUI.WindowTitle='LabelLens Backend'; .venv\Scripts\uvicorn.exe backend.app.main:app --reload --reload-dir backend --reload-dir src --port 8000"

# Start Frontend
Start-Process powershell -ArgumentList "-NoExit", "-Command", "$Host.UI.RawUI.WindowTitle='LabelLens Frontend'; Set-Location frontend; npm run dev"

Write-Host "🚀 Backend started at: http://localhost:8000 (Swagger: http://localhost:8000/docs)" -ForegroundColor Green
Write-Host "🚀 Frontend started at: http://localhost:5173" -ForegroundColor Green

Start-Sleep -Seconds 2
Start-Process "http://localhost:5173"

