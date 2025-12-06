# TurboTax Refund Prediction Demo - Makefile

.PHONY: setup install data train serve clean help

# Default Python command
PYTHON := python3

help:
	@echo "TurboTax Refund Prediction Demo"
	@echo "================================"
	@echo ""
	@echo "Available commands:"
	@echo "  make setup    - Create venv and install dependencies"
	@echo "  make data     - Generate synthetic training data"
	@echo "  make train    - Train the XGBoost model"
	@echo "  make serve    - Start the API server"
	@echo "  make demo     - Run complete demo (setup + data + train + serve)"
	@echo "  make clean    - Remove generated files"
	@echo ""

setup:
	@echo "📦 Setting up virtual environment..."
	@test -d venv || $(PYTHON) -m venv venv
	@. venv/bin/activate && pip install -q --upgrade pip && pip install -q -r requirements.txt
	@echo "✅ Setup complete"

install: setup

data: setup
	@echo "📊 Generating training data..."
	@. venv/bin/activate && $(PYTHON) src/data_generator.py

train: setup
	@echo "🧠 Training XGBoost model..."
	@. venv/bin/activate && $(PYTHON) src/model_training.py

serve: setup
	@echo "🌐 Starting API server..."
	@echo "   API: http://localhost:8000"
	@echo "   Docs: http://localhost:8000/docs"
	@echo ""
	@. venv/bin/activate && cd src && uvicorn prediction_service:app --reload --port 8000

demo: setup data train serve

clean:
	@echo "🧹 Cleaning generated files..."
	rm -rf data/
	rm -rf models/
	rm -rf venv/
	rm -rf __pycache__/
	rm -rf src/__pycache__/
	rm -rf .pytest_cache/
	find . -name "*.pyc" -delete
	@echo "✅ Clean complete"

