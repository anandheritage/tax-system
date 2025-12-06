#!/bin/bash

# TurboTax Refund Prediction Demo Runner
# This script sets up and runs the complete demo

set -e

echo "🚀 TurboTax Refund Prediction Demo"
echo "=================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check Python version
PYTHON_CMD=""
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "❌ Python not found. Please install Python 3.8+"
    exit 1
fi

echo -e "${BLUE}📦 Step 1: Setting up virtual environment...${NC}"
if [ ! -d "venv" ]; then
    $PYTHON_CMD -m venv venv
    echo "   Created virtual environment"
else
    echo "   Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

echo -e "${BLUE}📦 Step 2: Installing dependencies...${NC}"
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "   Dependencies installed"

echo ""
echo -e "${BLUE}📊 Step 3: Generating training data...${NC}"
if [ ! -f "data/training_data.csv" ]; then
    $PYTHON_CMD src/data_generator.py
else
    echo "   Training data already exists (data/training_data.csv)"
    echo "   Delete it to regenerate"
fi

echo ""
echo -e "${BLUE}🧠 Step 4: Training XGBoost model...${NC}"
if [ ! -f "models/xgboost_model.json" ]; then
    $PYTHON_CMD src/model_training.py
else
    echo "   Model already trained (models/xgboost_model.json)"
    echo "   Delete it to retrain"
fi

echo ""
echo -e "${GREEN}✅ Setup complete!${NC}"
echo ""
echo "=================================="
echo -e "${YELLOW}Starting services...${NC}"
echo "=================================="
echo ""
echo "🌐 API Server: http://localhost:8000"
echo "📚 API Docs:   http://localhost:8000/docs"
echo "🖥️  Frontend:   Open frontend/index.html in browser"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the API server
cd src
uvicorn prediction_service:app --reload --host 0.0.0.0 --port 8000

