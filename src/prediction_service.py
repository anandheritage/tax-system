"""
FastAPI Prediction Service for Tax Refund Status

Provides REST endpoints for:
- Getting refund status predictions
- Model health checks
- Feature importance inspection
"""

import os
from datetime import datetime, timedelta
from typing import Optional, List
from enum import Enum

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_training import RefundPredictionModel


# ============================================================================
# Pydantic Models
# ============================================================================

class FilingMethod(str, Enum):
    E_FILE = "E_FILE"
    PAPER = "PAPER"


class RefundMethod(str, Enum):
    DIRECT_DEPOSIT = "DIRECT_DEPOSIT"
    CHECK = "CHECK"


class RefundStatus(str, Enum):
    FILED = "FILED"
    RECEIVED = "RECEIVED"
    PROCESSING = "PROCESSING"
    APPROVED = "APPROVED"
    SENT = "SENT"
    COMPLETED = "COMPLETED"


class TaxpayerProfile(BaseModel):
    """Historical taxpayer information for prediction."""
    years_of_filing: int = Field(ge=1, le=50, description="Years of filing history")
    avg_refund_amount_3y: float = Field(ge=0, description="3-year average refund")
    avg_income_3y: float = Field(ge=0, description="3-year average income")
    num_amended_returns: int = Field(ge=0, default=0)
    num_audits: int = Field(ge=0, default=0)
    typical_num_forms: int = Field(ge=1, default=5)
    uses_schedule_c: bool = Field(default=False, description="Business income")
    uses_schedule_d: bool = Field(default=False, description="Capital gains")
    uses_schedule_e: bool = Field(default=False, description="Rental/partnership")
    address_changes_5y: int = Field(ge=0, default=0)


class FilingInfo(BaseModel):
    """Current filing information."""
    filing_method: FilingMethod = FilingMethod.E_FILE
    refund_method: RefundMethod = RefundMethod.DIRECT_DEPOSIT
    refund_amount: float = Field(ge=0, description="Expected refund amount")
    filing_date: str = Field(description="Filing date (YYYY-MM-DD)")
    current_status: RefundStatus = RefundStatus.PROCESSING
    has_issues: bool = False
    requires_additional_info: bool = False


class PredictionRequest(BaseModel):
    """Request body for refund prediction."""
    taxpayer: TaxpayerProfile
    filing: FilingInfo
    
    class Config:
        json_schema_extra = {
            "example": {
                "taxpayer": {
                    "years_of_filing": 12,
                    "avg_refund_amount_3y": 3200.50,
                    "avg_income_3y": 75000,
                    "num_amended_returns": 0,
                    "num_audits": 0,
                    "typical_num_forms": 5,
                    "uses_schedule_c": False,
                    "uses_schedule_d": True,
                    "uses_schedule_e": False,
                    "address_changes_5y": 1
                },
                "filing": {
                    "filing_method": "E_FILE",
                    "refund_method": "DIRECT_DEPOSIT",
                    "refund_amount": 3500.00,
                    "filing_date": "2024-02-15",
                    "current_status": "PROCESSING",
                    "has_issues": False,
                    "requires_additional_info": False
                }
            }
        }


class TimelineEvent(BaseModel):
    """Status timeline event."""
    status: RefundStatus
    date: str
    description: str


class PredictionResponse(BaseModel):
    """Response with refund prediction."""
    status: str
    tax_year: int
    current_status: RefundStatus
    refund_amount: float
    prediction: dict
    status_timeline: List[TimelineEvent]
    model_info: dict


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_metrics: Optional[dict]
    timestamp: str


class FeatureImportanceResponse(BaseModel):
    """Feature importance response."""
    features: List[dict]
    total_features: int


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="TurboTax Refund Prediction API",
    description="AI-powered tax refund timeline predictions using XGBoost",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
model: Optional[RefundPredictionModel] = None


@app.on_event("startup")
async def load_model():
    """Load the trained model on startup."""
    global model
    
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    
    if not os.path.exists(os.path.join(model_dir, 'xgboost_model.json')):
        print("⚠️  Warning: Model not found. Run training first.")
        print("   python src/model_training.py")
        return
    
    model = RefundPredictionModel()
    model.load(model_dir)
    print("✅ Model loaded successfully")


def _generate_timeline(filing_date: str, current_status: RefundStatus) -> List[TimelineEvent]:
    """Generate a realistic status timeline."""
    filing_dt = datetime.strptime(filing_date, "%Y-%m-%d")
    timeline = []
    
    status_order = ['FILED', 'RECEIVED', 'PROCESSING', 'APPROVED', 'SENT', 'COMPLETED']
    status_descriptions = {
        'FILED': 'Tax return submitted',
        'RECEIVED': 'IRS acknowledged receipt',
        'PROCESSING': 'Return under review',
        'APPROVED': 'Refund approved',
        'SENT': 'Refund sent to bank/mail',
        'COMPLETED': 'Refund deposited/delivered',
    }
    
    current_idx = status_order.index(current_status.value)
    
    for i, status in enumerate(status_order[:current_idx + 1]):
        # Calculate approximate date for each status
        if status == 'FILED':
            date = filing_dt
        elif status == 'RECEIVED':
            date = filing_dt + timedelta(days=1)
        elif status == 'PROCESSING':
            date = filing_dt + timedelta(days=3)
        elif status == 'APPROVED':
            date = filing_dt + timedelta(days=14)
        elif status == 'SENT':
            date = filing_dt + timedelta(days=18)
        else:
            date = filing_dt + timedelta(days=21)
        
        timeline.append(TimelineEvent(
            status=RefundStatus(status),
            date=date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            description=status_descriptions[status]
        ))
    
    return timeline


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API and model health."""
    return HealthResponse(
        status="healthy" if model else "degraded",
        model_loaded=model is not None,
        model_metrics=model.metrics if model else None,
        timestamp=datetime.now().isoformat()
    )


@app.post("/v1/predict", response_model=PredictionResponse)
async def predict_refund(request: PredictionRequest):
    """
    Predict tax refund timeline.
    
    Takes taxpayer profile and current filing information to predict
    when the refund will be available.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model is trained and loaded."
        )
    
    # Parse filing date to get filing week
    try:
        filing_dt = datetime.strptime(request.filing.filing_date, "%Y-%m-%d")
        filing_week = filing_dt.isocalendar()[1]
        tax_year = filing_dt.year
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid filing_date format. Use YYYY-MM-DD."
        )
    
    # Prepare dataframe for prediction
    data = {
        'filing_method': request.filing.filing_method.value,
        'refund_method': request.filing.refund_method.value,
        'refund_amount': request.filing.refund_amount,
        'has_issues': request.filing.has_issues,
        'requires_additional_info': request.filing.requires_additional_info,
        'current_status': request.filing.current_status.value,
        'filing_week': filing_week,
        **request.taxpayer.model_dump()
    }
    df = pd.DataFrame([data])
    
    # Make prediction
    predictions, confidence = model.predict(df)
    predicted_days = max(1, int(predictions[0]))
    conf_score = float(confidence[0])
    
    # Calculate predicted date
    predicted_date = filing_dt + timedelta(days=predicted_days)
    days_remaining = max(0, (predicted_date - datetime.now()).days)
    
    # Generate timeline
    timeline = _generate_timeline(
        request.filing.filing_date,
        request.filing.current_status
    )
    
    return PredictionResponse(
        status="available",
        tax_year=tax_year,
        current_status=request.filing.current_status,
        refund_amount=request.filing.refund_amount,
        prediction={
            "predicted_date": predicted_date.strftime("%Y-%m-%d"),
            "confidence": round(conf_score, 4),
            "days_remaining": days_remaining,
            "processing_days_total": predicted_days
        },
        status_timeline=timeline,
        model_info={
            "model_type": "XGBoost",
            "version": "1.0.0",
            "val_mae_days": round(model.metrics.get('val_mae', 0), 2)
        }
    )


@app.get("/v1/predict/quick")
async def quick_predict(
    refund_amount: float = Query(..., description="Expected refund amount"),
    filing_method: FilingMethod = Query(FilingMethod.E_FILE),
    filing_date: str = Query(..., description="Filing date (YYYY-MM-DD)"),
    has_issues: bool = Query(False),
):
    """
    Quick prediction with minimal inputs.
    
    Uses default values for taxpayer profile for a fast estimate.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Default taxpayer profile
    request = PredictionRequest(
        taxpayer=TaxpayerProfile(
            years_of_filing=5,
            avg_refund_amount_3y=refund_amount,
            avg_income_3y=60000,
        ),
        filing=FilingInfo(
            filing_method=filing_method,
            refund_amount=refund_amount,
            filing_date=filing_date,
            has_issues=has_issues,
        )
    )
    
    return await predict_refund(request)


@app.get("/v1/features/importance", response_model=FeatureImportanceResponse)
async def get_feature_importance():
    """Get model feature importance scores."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    importance = model.get_feature_importance()
    features = [
        {"name": name, "importance": round(score, 4)}
        for name, score in importance.items()
    ]
    
    return FeatureImportanceResponse(
        features=features,
        total_features=len(features)
    )


@app.get("/v1/model/metrics")
async def get_model_metrics():
    """Get model training metrics."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "metrics": model.metrics,
        "feature_importance": model.get_feature_importance()
    }


# ============================================================================
# Run with: uvicorn prediction_service:app --reload --port 8000
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

