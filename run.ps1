# Predictive Health Guardian - Windows PowerShell Launch Script
# Compatible with PowerShell 7.5.4 on Windows 11

Write-Host "🏥 Predictive Health Guardian - Setup & Launch Script" -ForegroundColor Cyan
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

# Check Python version
try {
    $pythonVersion = (python --version 2>&1) -replace "Python ", ""
    Write-Host "✓ Python version: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Python not found. Please install Python 3.8+ from python.org" -ForegroundColor Red
    exit 1
}

# Check if virtual environment exists
if (-Not (Test-Path "venv")) {
    Write-Host "📦 Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
}

# Activate virtual environment
Write-Host "🔧 Activating virtual environment..." -ForegroundColor Yellow
& ".\venv\Scripts\Activate.ps1"

# Install dependencies
Write-Host "📥 Installing/updating dependencies..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet

# Check if .env exists
if (-Not (Test-Path ".env")) {
    Write-Host ""
    Write-Host "⚠️  Warning: .env file not found!" -ForegroundColor Yellow
    if (Test-Path ".env.example") {
        Write-Host "📝 Creating .env from .env.example..." -ForegroundColor Yellow
        Copy-Item ".env.example" ".env"
    } else {
        Write-Host "📝 Creating default .env file..." -ForegroundColor Yellow
        @"
# OpenAI API Key (required for LLM agents)
OPENAI_API_KEY=sk-your-key-here

# Optional: Change LLM model
OPENAI_MODEL=gpt-4-turbo

# Optional: API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Optional: Streamlit Configuration
STREAMLIT_PORT=8501
"@ | Out-File -FilePath ".env" -Encoding UTF8
    }
    Write-Host ""
    Write-Host "❗ IMPORTANT: Edit .env and add your OPENAI_API_KEY" -ForegroundColor Red
    Write-Host "   Then run this script again." -ForegroundColor Red
    Write-Host ""
    exit 1
}

# Check if models exist
if (-Not (Test-Path "model_diabetes.pkl")) {
    Write-Host "🤖 ML models not found. Training models..." -ForegroundColor Yellow
    python data.py
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Models trained successfully!" -ForegroundColor Green
    } else {
        Write-Host "❌ Model training failed. Check errors above." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "✓ ML models found" -ForegroundColor Green
}

# Check if API key is set (Google Gemini)
$envContent = Get-Content ".env" -Raw
if (-Not ($envContent -match "GOOGLE_API_KEY=AIza[a-zA-Z0-9_-]+")) {
    Write-Host ""
    Write-Host "❌ ERROR: GOOGLE_API_KEY not configured in .env" -ForegroundColor Red
    Write-Host "   Please add your Google Gemini API key to .env file" -ForegroundColor Red
    Write-Host ""
    Write-Host "   Get your key from: https://aistudio.google.com/app/apikey" -ForegroundColor Cyan
    Write-Host "   Example: GOOGLE_API_KEY=AIzaSyAbc123YourKeyHere" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}


Write-Host ""
Write-Host "✅ Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "🚀 Starting services..." -ForegroundColor Cyan
Write-Host ""

# Start FastAPI in background
Write-Host "Starting FastAPI backend on http://localhost:8000..." -ForegroundColor Yellow
$apiJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    & ".\venv\Scripts\Activate.ps1"
    python api.py
}
Write-Host "   Job ID: $($apiJob.Id)" -ForegroundColor Gray

# Wait for API to start
Write-Host "   Waiting for API to be ready..." -ForegroundColor Gray
Start-Sleep -Seconds 5

# Check if API is running
try {
    $response = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
    if ($response.StatusCode -eq 200) {
        Write-Host "   ✓ API is healthy" -ForegroundColor Green
    }
} catch {
    Write-Host "   ❌ API failed to start. Checking logs..." -ForegroundColor Red
    Write-Host ""
    Receive-Job -Job $apiJob
    Write-Host ""
    Write-Host "Stopping services..." -ForegroundColor Yellow
    Stop-Job -Job $apiJob
    Remove-Job -Job $apiJob
    exit 1
}

Write-Host ""
Write-Host "Starting Streamlit UI on http://localhost:8501..." -ForegroundColor Yellow
$streamlitJob = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    & ".\venv\Scripts\Activate.ps1"
    streamlit run app.py
}
Write-Host "   Job ID: $($streamlitJob.Id)" -ForegroundColor Gray

Write-Host ""
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host "✅ All services running!" -ForegroundColor Green
Write-Host ""
Write-Host "📖 Access points:" -ForegroundColor Cyan
Write-Host "   • Streamlit UI:  http://localhost:8501" -ForegroundColor White
Write-Host "   • FastAPI:       http://localhost:8000" -ForegroundColor White
Write-Host "   • API Docs:      http://localhost:8000/docs" -ForegroundColor White
Write-Host ""
Write-Host "📊 Tech Stack:" -ForegroundColor Cyan
Write-Host "   • 4 LangGraph AI Agents" -ForegroundColor White
Write-Host "   • 5 RandomForest ML Models (22 features)" -ForegroundColor White
Write-Host "   • Real-time Weather & AQI data" -ForegroundColor White
Write-Host "   • Environmental + Lifestyle risk analysis" -ForegroundColor White
Write-Host ""
Write-Host "🛑 To stop all services, press Ctrl+C" -ForegroundColor Yellow
Write-Host "======================================================" -ForegroundColor Cyan
Write-Host ""

# Monitor jobs and handle Ctrl+C
try {
    while ($true) {
        # Check if jobs are still running
        if ((Get-Job -Id $apiJob.Id).State -ne "Running") {
            Write-Host ""
            Write-Host "⚠️  FastAPI stopped unexpectedly. Logs:" -ForegroundColor Yellow
            Receive-Job -Job $apiJob
            break
        }
        if ((Get-Job -Id $streamlitJob.Id).State -ne "Running") {
            Write-Host ""
            Write-Host "⚠️  Streamlit stopped unexpectedly. Logs:" -ForegroundColor Yellow
            Receive-Job -Job $streamlitJob
            break
        }
        
        Start-Sleep -Seconds 2
    }
} finally {
    # Cleanup on exit
    Write-Host ""
    Write-Host "🛑 Stopping services..." -ForegroundColor Yellow
    
    Stop-Job -Job $apiJob -ErrorAction SilentlyContinue
    Stop-Job -Job $streamlitJob -ErrorAction SilentlyContinue
    
    Remove-Job -Job $apiJob -Force -ErrorAction SilentlyContinue
    Remove-Job -Job $streamlitJob -Force -ErrorAction SilentlyContinue
    
    # Kill any remaining Python processes on ports 8000 and 8501
    $apiProcess = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
    $streamlitProcess = Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
    
    if ($apiProcess) {
        Stop-Process -Id $apiProcess -Force -ErrorAction SilentlyContinue
    }
    if ($streamlitProcess) {
        Stop-Process -Id $streamlitProcess -Force -ErrorAction SilentlyContinue
    }
    
    Write-Host "✅ Services stopped" -ForegroundColor Green
    Write-Host ""
}
