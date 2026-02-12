"""
Advanced Models Module for Support Ticket Classification
This module contains implementations of advanced ML models including XGBoost, LightGBM, and CatBoost.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from typing import Dict, Tuple
import joblib


class XGBoostClassifier:
    """XGBoost classifier wrapper with optimized parameters."""
    
    def __init__(self, **kwargs):
        """Initialize XGBoost classifier."""
        default_params = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'objective': 'multi:softmax',
            'random_state': 42,
            'n_jobs': -1
        }
        default_params.update(kwargs)
        self.model = xgb.XGBClassifier(**default_params)
        
    def fit(self, X, y):
        """Train the model."""
        print("🔧 Training XGBoost model...")
        self.model.fit(X, y)
        print("✅ XGBoost training complete!")
        return self
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores."""
        importance = self.model.feature_importances_
        if feature_names is not None:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class LightGBMClassifier:
    """LightGBM classifier wrapper with optimized parameters."""
    
    def __init__(self, **kwargs):
        """Initialize LightGBM classifier."""
        default_params = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        default_params.update(kwargs)
        self.model = lgb.LGBMClassifier(**default_params)
        
    def fit(self, X, y):
        """Train the model."""
        print("🔧 Training LightGBM model...")
        self.model.fit(X, y)
        print("✅ LightGBM training complete!")
        return self
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores."""
        importance = self.model.feature_importances_
        if feature_names is not None:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class CatBoostClassifier:
    """CatBoost classifier wrapper with optimized parameters."""
    
    def __init__(self, **kwargs):
        """Initialize CatBoost classifier."""
        default_params = {
            'iterations': 100,
            'learning_rate': 0.1,
            'depth': 6,
            'random_state': 42,
            'verbose': False
        }
        default_params.update(kwargs)
        self.model = cb.CatBoostClassifier(**default_params)
        
    def fit(self, X, y):
        """Train the model."""
        print("🔧 Training CatBoost model...")
        self.model.fit(X, y)
        print("✅ CatBoost training complete!")
        return self
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance scores."""
        importance = self.model.feature_importances_
        if feature_names is not None:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class EnsembleClassifier:
    """Ensemble classifier combining multiple models using voting."""
    
    def __init__(self, models: Dict, voting: str = 'soft'):
        """
        Initialize ensemble classifier.
        
        Args:
            models: Dictionary of {model_name: model_instance}
            voting: 'hard' for majority voting, 'soft' for weighted probabilities
        """
        self.models = models
        self.voting = voting
        
    def fit(self, X, y):
        """Train all models in the ensemble."""
        print("🔧 Training ensemble models...")
        for name, model in self.models.items():
            print(f"   Training {name}...")
            model.fit(X, y)
        print("✅ Ensemble training complete!")
        return self
    
    def predict(self, X):
        """Make predictions using ensemble voting."""
        if self.voting == 'hard':
            # Majority voting
            predictions = np.array([model.predict(X) for model in self.models.values()])
            # Get most common prediction for each sample
            final_predictions = []
            for i in range(predictions.shape[1]):
                votes = predictions[:, i]
                final_predictions.append(np.bincount(votes).argmax())
            return np.array(final_predictions)
        else:
            # Soft voting (average probabilities)
            probas = np.array([model.predict_proba(X) for model in self.models.values()])
            avg_proba = np.mean(probas, axis=0)
            return np.argmax(avg_proba, axis=1)
    
    def predict_proba(self, X):
        """Predict class probabilities using ensemble."""
        probas = np.array([model.predict_proba(X) for model in self.models.values()])
        return np.mean(probas, axis=0)


def train_all_advanced_models(X_train, y_train, X_test, y_test) -> Dict:
    """
    Train all advanced models and return results.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary with trained models and their performance
    """
    results = {}
    
    # XGBoost
    xgb_model = XGBoostClassifier()
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_pred)
    
    results['xgboost'] = {
        'model': xgb_model,
        'accuracy': xgb_acc,
        'predictions': xgb_pred
    }
    print(f"📊 XGBoost Accuracy: {xgb_acc:.4f}")
    
    # LightGBM
    lgb_model = LightGBMClassifier()
    lgb_model.fit(X_train, y_train)
    lgb_pred = lgb_model.predict(X_test)
    lgb_acc = accuracy_score(y_test, lgb_pred)
    
    results['lightgbm'] = {
        'model': lgb_model,
        'accuracy': lgb_acc,
        'predictions': lgb_pred
    }
    print(f"📊 LightGBM Accuracy: {lgb_acc:.4f}")
    
    # CatBoost
    cat_model = CatBoostClassifier()
    cat_model.fit(X_train, y_train)
    cat_pred = cat_model.predict(X_test)
    cat_acc = accuracy_score(y_test, cat_pred)
    
    results['catboost'] = {
        'model': cat_model,
        'accuracy': cat_acc,
        'predictions': cat_pred
    }
    print(f"📊 CatBoost Accuracy: {cat_acc:.4f}")
    
    # Ensemble
    ensemble_models = {
        'xgboost': xgb_model,
        'lightgbm': lgb_model,
        'catboost': cat_model
    }
    ensemble = EnsembleClassifier(ensemble_models, voting='soft')
    ensemble_pred = ensemble.predict(X_test)
    ensemble_acc = accuracy_score(y_test, ensemble_pred)
    
    results['ensemble'] = {
        'model': ensemble,
        'accuracy': ensemble_acc,
        'predictions': ensemble_pred
    }
    print(f"📊 Ensemble Accuracy: {ensemble_acc:.4f}")
    
    return results


def save_advanced_model(model, filepath: str):
    """Save advanced model to file."""
    joblib.dump(model, filepath)
    print(f"✅ Model saved to {filepath}")


def load_advanced_model(filepath: str):
    """Load advanced model from file."""
    model = joblib.load(filepath)
    print(f"✅ Model loaded from {filepath}")
    return model
