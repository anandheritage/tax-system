"""
XGBoost Model Training Pipeline for Tax Refund Prediction

Trains a gradient boosting model to predict:
1. Number of days until refund is available
2. Confidence score for the prediction
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Tuple

import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class RefundPredictionModel:
    """
    XGBoost-based model for predicting tax refund processing time.
    
    Features used for prediction:
    - Filing characteristics (method, amount, date)
    - Taxpayer history (years filing, previous issues)
    - Complexity factors (schedules used, number of forms)
    - Current processing status
    """
    
    FEATURE_COLUMNS = [
        'filing_method_encoded',
        'refund_method_encoded',
        'refund_amount',
        'has_issues',
        'requires_additional_info',
        'years_of_filing',
        'avg_refund_amount_3y',
        'avg_income_3y',
        'num_amended_returns',
        'num_audits',
        'typical_num_forms',
        'uses_schedule_c',
        'uses_schedule_d',
        'uses_schedule_e',
        'address_changes_5y',
        'filing_week',
        'current_status_encoded',
    ]
    
    TARGET_COLUMN = 'processing_days'
    
    def __init__(self, model_params: Dict[str, Any] = None):
        """Initialize the model with XGBoost parameters."""
        self.model_params = model_params or {
            'n_estimators': 200,
            'max_depth': 8,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 5,
            'random_state': 42,
            'n_jobs': -1,
            'objective': 'reg:squarederror',
        }
        
        self.model = None
        self.label_encoders = {}
        self.feature_importance = None
        self.metrics = {}
        
    def _encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables for XGBoost."""
        df = df.copy()
        
        categorical_cols = [
            ('filing_method', 'filing_method_encoded'),
            ('refund_method', 'refund_method_encoded'),
            ('current_status', 'current_status_encoded'),
        ]
        
        for source_col, target_col in categorical_cols:
            if source_col in df.columns:
                if fit:
                    self.label_encoders[source_col] = LabelEncoder()
                    df[target_col] = self.label_encoders[source_col].fit_transform(df[source_col])
                else:
                    # Handle unseen categories gracefully
                    df[target_col] = df[source_col].apply(
                        lambda x: self.label_encoders[source_col].transform([x])[0]
                        if x in self.label_encoders[source_col].classes_
                        else -1
                    )
        
        # Convert boolean columns to int
        bool_cols = ['has_issues', 'requires_additional_info', 
                     'uses_schedule_c', 'uses_schedule_d', 'uses_schedule_e']
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
        
        return df
    
    def prepare_features(self, df: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Prepare feature matrix from raw dataframe."""
        df_encoded = self._encode_categorical(df, fit=fit)
        
        # Ensure all feature columns exist
        for col in self.FEATURE_COLUMNS:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        return df_encoded[self.FEATURE_COLUMNS].values
    
    def train(
        self,
        train_df: pd.DataFrame,
        validation_split: float = 0.2
    ) -> Dict[str, float]:
        """
        Train the XGBoost model on the provided data.
        
        Args:
            train_df: Training dataframe with features and target
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary of training metrics
        """
        print("🔧 Preparing features...")
        X = self.prepare_features(train_df, fit=True)
        y = train_df[self.TARGET_COLUMN].values
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )
        
        print(f"📊 Training set: {len(X_train):,} samples")
        print(f"📊 Validation set: {len(X_val):,} samples")
        
        # Initialize and train model
        print("\n🚀 Training XGBoost model...")
        self.model = xgb.XGBRegressor(**self.model_params)
        
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=True
        )
        
        # Calculate predictions
        y_train_pred = self.model.predict(X_train)
        y_val_pred = self.model.predict(X_val)
        
        # Calculate metrics
        self.metrics = {
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'train_r2': r2_score(y_train, y_train_pred),
            'val_mae': mean_absolute_error(y_val, y_val_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred)),
            'val_r2': r2_score(y_val, y_val_pred),
        }
        
        # Store feature importance
        self.feature_importance = dict(zip(
            self.FEATURE_COLUMNS,
            self.model.feature_importances_
        ))
        
        print("\n📈 Training Results:")
        print(f"   Train MAE: {self.metrics['train_mae']:.2f} days")
        print(f"   Train RMSE: {self.metrics['train_rmse']:.2f} days")
        print(f"   Train R²: {self.metrics['train_r2']:.4f}")
        print(f"   Val MAE: {self.metrics['val_mae']:.2f} days")
        print(f"   Val RMSE: {self.metrics['val_rmse']:.2f} days")
        print(f"   Val R²: {self.metrics['val_r2']:.4f}")
        
        return self.metrics
    
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions with confidence scores.
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X = self.prepare_features(df, fit=False)
        predictions = self.model.predict(X)
        
        # Calculate confidence based on feature completeness and historical accuracy
        # Higher confidence for e-file, no issues, more filing history
        confidence = self._calculate_confidence(df, predictions)
        
        return predictions, confidence
    
    def _calculate_confidence(self, df: pd.DataFrame, predictions: np.ndarray) -> np.ndarray:
        """
        Calculate confidence scores for predictions.
        
        Confidence is higher when:
        - Filing method is e-file (more predictable)
        - No issues or additional info required
        - More years of filing history
        - Standard processing (no complex schedules)
        """
        confidence = np.ones(len(df)) * 0.85  # Base confidence
        
        # E-file is more predictable
        if 'filing_method' in df.columns:
            confidence[df['filing_method'] == 'E_FILE'] += 0.05
            confidence[df['filing_method'] == 'PAPER'] -= 0.10
        
        # Issues reduce confidence
        if 'has_issues' in df.columns:
            confidence[df['has_issues'] == True] -= 0.20
        
        if 'requires_additional_info' in df.columns:
            confidence[df['requires_additional_info'] == True] -= 0.15
        
        # More filing history increases confidence
        if 'years_of_filing' in df.columns:
            confidence += np.minimum(df['years_of_filing'].values / 100, 0.10)
        
        # Complex schedules reduce confidence slightly
        for schedule in ['uses_schedule_c', 'uses_schedule_d', 'uses_schedule_e']:
            if schedule in df.columns:
                confidence[df[schedule] == True] -= 0.02
        
        # Clamp confidence between 0.5 and 0.98
        confidence = np.clip(confidence, 0.50, 0.98)
        
        return confidence
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores."""
        if self.feature_importance is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Sort by importance
        return dict(sorted(
            self.feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        ))
    
    def save(self, model_dir: str):
        """Save model and encoders to disk."""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save XGBoost model
        model_path = os.path.join(model_dir, 'xgboost_model.json')
        self.model.save_model(model_path)
        
        # Save label encoders
        encoders_path = os.path.join(model_dir, 'label_encoders.joblib')
        joblib.dump(self.label_encoders, encoders_path)
        
        # Convert numpy types to Python types for JSON serialization
        def convert_to_python(obj):
            if isinstance(obj, dict):
                return {k: convert_to_python(v) for k, v in obj.items()}
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        # Save metadata
        metadata = {
            'feature_columns': self.FEATURE_COLUMNS,
            'target_column': self.TARGET_COLUMN,
            'model_params': self.model_params,
            'metrics': convert_to_python(self.metrics),
            'feature_importance': convert_to_python(self.feature_importance),
            'trained_at': datetime.now().isoformat(),
        }
        metadata_path = os.path.join(model_dir, 'model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Model saved to {model_dir}/")
    
    def load(self, model_dir: str):
        """Load model and encoders from disk."""
        # Load XGBoost model
        model_path = os.path.join(model_dir, 'xgboost_model.json')
        self.model = xgb.XGBRegressor()
        self.model.load_model(model_path)
        
        # Load label encoders
        encoders_path = os.path.join(model_dir, 'label_encoders.joblib')
        self.label_encoders = joblib.load(encoders_path)
        
        # Load metadata
        metadata_path = os.path.join(model_dir, 'model_metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.metrics = metadata.get('metrics', {})
        self.feature_importance = metadata.get('feature_importance', {})
        
        print(f"✅ Model loaded from {model_dir}/")


def main():
    """Train and save the prediction model."""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'training_data.csv')
    model_dir = os.path.join(base_dir, 'models')
    
    # Check if training data exists
    if not os.path.exists(data_path):
        print("❌ Training data not found. Run data_generator.py first.")
        print("   python src/data_generator.py")
        return
    
    print("📂 Loading training data...")
    df = pd.read_csv(data_path)
    print(f"   Loaded {len(df):,} records")
    
    # Initialize and train model
    model = RefundPredictionModel()
    metrics = model.train(df)
    
    # Show feature importance
    print("\n🔍 Feature Importance (Top 10):")
    importance = model.get_feature_importance()
    for i, (feature, score) in enumerate(list(importance.items())[:10]):
        bar = '█' * int(score * 50)
        print(f"   {i+1:2}. {feature:30} {score:.4f} {bar}")
    
    # Save model
    model.save(model_dir)
    
    # Test prediction on a sample
    print("\n🧪 Sample Predictions:")
    sample_df = df.sample(5, random_state=123)
    predictions, confidence = model.predict(sample_df)
    
    for i, (_, row) in enumerate(sample_df.iterrows()):
        print(f"\n   Filing {i+1}:")
        print(f"      Method: {row['filing_method']}, Amount: ${row['refund_amount']:,.2f}")
        print(f"      Status: {row['current_status']}")
        print(f"      Actual days: {row['processing_days']}")
        print(f"      Predicted: {predictions[i]:.1f} days (confidence: {confidence[i]:.1%})")


if __name__ == '__main__':
    main()

