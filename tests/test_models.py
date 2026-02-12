"""
Unit tests for model training module.
"""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_training import (
    train_classifier,
    evaluate_model,
    compare_models
)


@pytest.fixture
def sample_data():
    """Create sample classification data for testing."""
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=3,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


class TestTrainClassifier:
    """Tests for train_classifier function."""
    
    def test_logistic_regression(self, sample_data):
        """Test training logistic regression model."""
        X_train, X_test, y_train, y_test = sample_data
        model = train_classifier(X_train, y_train, model_type='logistic_regression')
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_random_forest(self, sample_data):
        """Test training random forest model."""
        X_train, X_test, y_train, y_test = sample_data
        model = train_classifier(X_train, y_train, model_type='random_forest')
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_naive_bayes(self, sample_data):
        """Test training naive bayes model."""
        X_train, X_test, y_train, y_test = sample_data
        # Convert to non-negative for Naive Bayes
        X_train_pos = np.abs(X_train)
        model = train_classifier(X_train_pos, y_train, model_type='naive_bayes')
        assert model is not None
    
    def test_invalid_model_type(self, sample_data):
        """Test that invalid model type raises error."""
        X_train, X_test, y_train, y_test = sample_data
        with pytest.raises(ValueError):
            train_classifier(X_train, y_train, model_type='invalid_model')


class TestEvaluateModel:
    """Tests for evaluate_model function."""
    
    def test_evaluation_metrics(self, sample_data):
        """Test that evaluation returns correct metrics."""
        X_train, X_test, y_train, y_test = sample_data
        model = train_classifier(X_train, y_train, model_type='logistic_regression')
        metrics, predictions = evaluate_model(model, X_test, y_test)
        
        # Check that all expected metrics are present
        assert 'accuracy' in metrics
        assert 'precision_macro' in metrics
        assert 'recall_macro' in metrics
        assert 'f1_macro' in metrics
        
        # Check that metrics are in valid range [0, 1]
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['f1_macro'] <= 1
    
    def test_predictions_shape(self, sample_data):
        """Test that predictions have correct shape."""
        X_train, X_test, y_train, y_test = sample_data
        model = train_classifier(X_train, y_train, model_type='logistic_regression')
        metrics, predictions = evaluate_model(model, X_test, y_test)
        
        assert len(predictions) == len(y_test)


class TestCompareModels:
    """Tests for compare_models function."""
    
    def test_model_comparison(self, sample_data):
        """Test comparing multiple models."""
        X_train, X_test, y_train, y_test = sample_data
        
        # Train multiple models
        lr_model = train_classifier(X_train, y_train, model_type='logistic_regression')
        rf_model = train_classifier(X_train, y_train, model_type='random_forest')
        
        models_dict = {
            'Logistic Regression': lr_model,
            'Random Forest': rf_model
        }
        
        results = compare_models(models_dict, X_test, y_test)
        
        # Check results dataframe
        assert len(results) == 2
        assert 'model_name' in results.columns
        assert 'accuracy' in results.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
