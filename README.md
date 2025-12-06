# TurboTax Refund Status Prediction Demo

🔮 **AI-powered tax refund timeline predictions using XGBoost**

This demo implements the ML prediction layer from the TurboTax Refund Status (TTRS) system design. It predicts when a user's tax refund will become available based on filing characteristics and historical patterns.

## 📖 Documentation

| Resource | Description |
|----------|-------------|
| [**Technical Documentation**](docs/TECHNICAL_DOCUMENTATION.md) | Deep dive into architecture, data pipeline, and model details |
| [**Architecture UI**](frontend/architecture.html) | Interactive visual guide to system flow |
| [**Prediction Demo**](frontend/index.html) | Try the prediction API with a visual interface |
| [**API Docs**](http://localhost:8000/docs) | Swagger UI (when server is running) |

## 🎯 Features

- **XGBoost Model**: Gradient boosting model trained on synthetic IRS-like data
- **Real-time Predictions**: FastAPI service with < 50ms response times
- **Confidence Scores**: Each prediction includes a confidence estimate
- **Interactive Frontend**: Modern web UI for testing predictions
- **Feature Importance**: Understand which factors most impact refund timing

## 📊 What the Model Predicts

Given taxpayer profile and current filing information, the model predicts:

1. **Days until refund** - Estimated processing time
2. **Predicted date** - When the refund will be available
3. **Confidence score** - How reliable the prediction is (50-98%)

### Key Features Used

| Feature | Description | Impact |
|---------|-------------|--------|
| `filing_method` | E-file vs Paper | E-file is ~4 weeks faster |
| `has_issues` | Filing has IRS flags | Adds 7-21 days delay |
| `uses_schedule_c` | Business income | Adds ~3 days review |
| `refund_amount` | Dollar amount | Large refunds get scrutiny |
| `filing_week` | Week of year filed | Peak season adds delays |
| `num_audits` | Historical audit count | Prior issues slow processing |

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Make the script executable and run
chmod +x run_demo.sh
./run_demo.sh
```

This will:
1. Create a virtual environment
2. Install dependencies
3. Generate training data (75,000 records)
4. Train the XGBoost model
5. Start the API server

### Option 2: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate synthetic training data
python src/data_generator.py

# Train the model
python src/model_training.py

# Start the API server
cd src
uvicorn prediction_service:app --reload --port 8000
```

### Access the Demo

- **Frontend**: Open `frontend/index.html` in your browser
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## 📁 Project Structure

```
tax-system/
├── src/
│   ├── data_generator.py     # Synthetic data generation
│   ├── model_training.py     # XGBoost training pipeline
│   └── prediction_service.py # FastAPI REST service
├── frontend/
│   └── index.html            # Interactive web demo
├── data/
│   └── training_data.csv     # Generated training data
├── models/
│   ├── xgboost_model.json    # Trained model
│   ├── label_encoders.joblib # Feature encoders
│   └── model_metadata.json   # Training metrics
├── requirements.txt
├── run_demo.sh
└── README.md
```

## 🔌 API Endpoints

### POST `/v1/predict`

Full prediction with taxpayer profile and filing details.

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "taxpayer": {
      "years_of_filing": 12,
      "avg_refund_amount_3y": 3200.50,
      "avg_income_3y": 75000,
      "typical_num_forms": 5,
      "uses_schedule_c": false,
      "uses_schedule_d": true
    },
    "filing": {
      "filing_method": "E_FILE",
      "refund_method": "DIRECT_DEPOSIT",
      "refund_amount": 3500.00,
      "filing_date": "2024-02-15",
      "current_status": "PROCESSING",
      "has_issues": false
    }
  }'
```

**Response:**

```json
{
  "status": "available",
  "tax_year": 2024,
  "current_status": "PROCESSING",
  "refund_amount": 3500.0,
  "prediction": {
    "predicted_date": "2024-03-01",
    "confidence": 0.8750,
    "days_remaining": 14,
    "processing_days_total": 15
  },
  "status_timeline": [...],
  "model_info": {
    "model_type": "XGBoost",
    "version": "1.0.0",
    "val_mae_days": 2.34
  }
}
```

### GET `/v1/predict/quick`

Quick prediction with minimal inputs.

```bash
curl "http://localhost:8000/v1/predict/quick?refund_amount=3500&filing_method=E_FILE&filing_date=2024-02-15"
```

### GET `/v1/features/importance`

Get model feature importance scores.

### GET `/health`

Check API and model health status.

## 📈 Model Performance

After training on 75,000 synthetic records:

| Metric | Training | Validation |
|--------|----------|------------|
| MAE | ~1.5 days | ~2.3 days |
| RMSE | ~2.1 days | ~3.1 days |
| R² | ~0.92 | ~0.87 |

## 🔧 Configuration

### Model Parameters

Edit `src/model_training.py` to adjust XGBoost hyperparameters:

```python
model_params = {
    'n_estimators': 200,      # Number of trees
    'max_depth': 8,           # Tree depth
    'learning_rate': 0.1,     # Learning rate
    'subsample': 0.8,         # Row sampling
    'colsample_bytree': 0.8,  # Column sampling
}
```

### Data Generation

Edit `src/data_generator.py` to adjust synthetic data:

```python
# In main():
generator.generate_training_dataset(
    n_taxpayers=25000,  # Records per year
    tax_year=2024
)
```

## 🏗️ Architecture

This demo implements the ML layer from the TTRS system design:

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend (HTML/JS)                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   FastAPI Prediction Service                 │
│  ┌────────────┐  ┌────────────┐  ┌────────────────────────┐ │
│  │   /predict │  │  /health   │  │  /features/importance  │ │
│  └────────────┘  └────────────┘  └────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    XGBoost Model Layer                       │
│  ┌────────────────┐  ┌─────────────────┐  ┌──────────────┐  │
│  │ Feature Prep   │  │   Prediction    │  │  Confidence  │  │
│  │ & Encoding     │──▶│    Model       │──▶│   Scoring    │  │
│  └────────────────┘  └─────────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## 🔒 Security Notes

This is a **demo implementation**. In production:

- All PII must be encrypted (AES-256)
- Data must stay in US regions only
- Add authentication/authorization
- Enable audit logging
- Use encrypted connections (TLS 1.3)

See the design document for full security requirements.

## 📝 License

Demo project for educational purposes.

---

Built with ❤️ for the TurboTax Refund Status System Design

