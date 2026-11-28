#!/bin/bash

# Set up environment variables for XGBoost on macOS
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"

# Activate virtual environment
source venv/bin/activate

# Start the FastAPI backend
echo "🚀 Starting Stock&Roll Backend..."
echo "📊 API Documentation: http://localhost:8000/docs"
echo "Press Ctrl+C to stop the server"
echo ""

cd /Users/evaaa/Desktop/Stock\&Roll
./venv/bin/python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
