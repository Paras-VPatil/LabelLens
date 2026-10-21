$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ScriptDir) { $ScriptDir = (Get-Location).Path }

Write-Host "Starting LabelLens Backend & Frontend from: $ScriptDir" -ForegroundColor Cyan

# Start Backend
Start-Process powershell -WorkingDirectory $ScriptDir -ArgumentList "-NoExit", "-Command", "[System.Console]::Title = 'LabelLens Backend'; Set-Location -LiteralPath '$ScriptDir'; .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir src --port 8000"

# Start Frontend
Start-Process powershell -WorkingDirectory "$ScriptDir\frontend" -ArgumentList "-NoExit", "-Command", "[System.Console]::Title = 'LabelLens Frontend'; Set-Location -LiteralPath '$ScriptDir\frontend'; `$env:NODE_OPTIONS='--max-old-space-size=4096'; npm run dev"

Write-Host "🚀 Backend starting at: http://localhost:8000 (Swagger: http://localhost:8000/docs)" -ForegroundColor Green
Write-Host "🚀 Frontend starting at: http://localhost:5173" -ForegroundColor Green

Start-Sleep -Seconds 2
Start-Process "http://localhost:5173"



