#!/bin/bash

echo "🏥 Predictive Health Guardian - Setup & Launch Script"
echo "======================================================"

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing/updating dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Check if .env exists
if [ ! -f ".env" ]; then
    echo "⚠️  Warning: .env file not found!"
    echo "📝 Creating .env from .env.example..."
    cp .env.example .env
    echo ""
    echo "❗ IMPORTANT: Edit .env and add your OPENAI_API_KEY"
    echo "   Then run this script again."
    exit 1
fi

# Check if models exist
if [ ! -f "model_diabetes.pkl" ]; then
    echo "🤖 ML models not found. Training models..."
    python data.py
    echo "✅ Models trained successfully!"
else
    echo "✓ ML models found"
fi

# Check if API key is set
if ! grep -q "sk-" .env; then
    echo ""
    echo "❌ ERROR: OPENAI_API_KEY not configured in .env"
    echo "   Please add your OpenAI API key to .env file"
    exit 1
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 Starting services..."
echo ""

# Start FastAPI in background
echo "Starting FastAPI backend on http://localhost:8000..."
python api.py > api.log 2>&1 &
API_PID=$!
echo "   PID: $API_PID"

# Wait for API to start
sleep 3

# Check if API is running
if curl -s http://localhost:8000/health > /dev/null; then
    echo "   ✓ API is healthy"
else
    echo "   ❌ API failed to start. Check api.log for errors."
    exit 1
fi

echo ""
echo "Starting Streamlit UI on http://localhost:8501..."
streamlit run app.py &
STREAMLIT_PID=$!
echo "   PID: $STREAMLIT_PID"

echo ""
echo "======================================================"
echo "✅ All services running!"
echo ""
echo "📖 Access points:"
echo "   • Streamlit UI:  http://localhost:8501"
echo "   • FastAPI:       http://localhost:8000"
echo "   • API Docs:      http://localhost:8000/docs"
echo ""
echo "🛑 To stop all services:"
echo "   kill $API_PID $STREAMLIT_PID"
echo ""
echo "📊 Tech Stack:"
echo "   • 4 LangGraph AI Agents"
echo "   • 5 RandomForest ML Models (22 features)"
echo "   • Real-time Weather & AQI data"
echo "   • Environmental + Lifestyle risk analysis"
echo ""
echo "Press Ctrl+C to stop all services"
echo "======================================================"

# Wait for user interrupt
trap "kill $API_PID $STREAMLIT_PID; echo ''; echo '🛑 Services stopped'; exit" INT
wait
