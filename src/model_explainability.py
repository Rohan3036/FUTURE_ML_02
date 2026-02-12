"""
Model Explainability Module for Support Ticket Classification
This module provides SHAP and LIME-based explanations for model predictions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_text import LimeTextExplainer
from typing import List, Dict
import warnings

warnings.filterwarnings('ignore')


class SHAPExplainer:
    """SHAP-based model explainer."""
    
    def __init__(self, model, X_train, feature_names=None):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model
            X_train: Training data for background
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        
        # Create explainer based on model type
        try:
            # Try TreeExplainer for tree-based models
            self.explainer = shap.TreeExplainer(model)
            print("✅ Using SHAP TreeExplainer")
        except:
            # Fall back to KernelExplainer
            self.explainer = shap.KernelExplainer(
                model.predict_proba, 
                shap.sample(X_train, 100)
            )
            print("✅ Using SHAP KernelExplainer")
    
    def explain_instance(self, X, index=0):
        """
        Explain a single prediction.
        
        Args:
            X: Feature matrix
            index: Index of instance to explain
            
        Returns:
            SHAP values for the instance
        """
        shap_values = self.explainer.shap_values(X[index:index+1])
        return shap_values
    
    def plot_waterfall(self, X, index=0, class_index=0, save_path=None):
        """
        Plot waterfall chart for a single prediction.
        
        Args:
            X: Feature matrix
            index: Index of instance to explain
            class_index: Class to explain
            save_path: Path to save plot
        """
        shap_values = self.explainer.shap_values(X[index:index+1])
        
        if isinstance(shap_values, list):
            shap_values = shap_values[class_index]
        
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[0],
                base_values=self.explainer.expected_value[class_index] if isinstance(self.explainer.expected_value, np.ndarray) else self.explainer.expected_value,
                data=X[index],
                feature_names=self.feature_names
            )
        )
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_summary(self, X, max_display=20, save_path=None):
        """
        Plot SHAP summary plot.
        
        Args:
            X: Feature matrix
            max_display: Maximum features to display
            save_path: Path to save plot
        """
        shap_values = self.explainer.shap_values(X)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            shap_values, 
            X, 
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_feature_importance(self, X, top_n=20):
        """
        Get feature importance based on SHAP values.
        
        Args:
            X: Feature matrix
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        shap_values = self.explainer.shap_values(X)
        
        if isinstance(shap_values, list):
            # Multi-class: average across classes
            shap_values = np.abs(shap_values).mean(axis=0)
        
        importance = np.abs(shap_values).mean(axis=0)
        
        if self.feature_names is not None:
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False).head(top_n)
        else:
            importance_df = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(len(importance))],
                'importance': importance
            }).sort_values('importance', ascending=False).head(top_n)
        
        return importance_df


class LIMEExplainer:
    """LIME-based text explainer."""
    
    def __init__(self, model, class_names, vectorizer=None):
        """
        Initialize LIME explainer.
        
        Args:
            model: Trained model
            class_names: List of class names
            vectorizer: Text vectorizer (optional)
        """
        self.model = model
        self.class_names = class_names
        self.vectorizer = vectorizer
        self.explainer = LimeTextExplainer(class_names=class_names)
    
    def predict_proba_wrapper(self, texts):
        """
        Wrapper for model prediction.
        
        Args:
            texts: List of text strings
            
        Returns:
            Probability predictions
        """
        if self.vectorizer is not None:
            features = self.vectorizer.transform(texts)
            return self.model.predict_proba(features)
        else:
            return self.model.predict_proba(texts)
    
    def explain_instance(self, text, num_features=10):
        """
        Explain a single text prediction.
        
        Args:
            text: Input text
            num_features: Number of features to show
            
        Returns:
            LIME explanation
        """
        explanation = self.explainer.explain_instance(
            text,
            self.predict_proba_wrapper,
            num_features=num_features
        )
        return explanation
    
    def visualize_explanation(self, text, num_features=10, save_path=None):
        """
        Visualize LIME explanation.
        
        Args:
            text: Input text
            num_features: Number of features to show
            save_path: Path to save HTML
        """
        explanation = self.explain_instance(text, num_features)
        
        # Show in notebook
        explanation.show_in_notebook(text=True)
        
        # Save to HTML if path provided
        if save_path:
            explanation.save_to_file(save_path)
            print(f"✅ Explanation saved to {save_path}")
        
        return explanation


def plot_feature_importance_comparison(importance_dict: Dict, top_n=20, save_path=None):
    """
    Plot feature importance comparison across different methods.
    
    Args:
        importance_dict: Dictionary of {method_name: importance_df}
        top_n: Number of top features to show
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, len(importance_dict), figsize=(6*len(importance_dict), 8))
    
    if len(importance_dict) == 1:
        axes = [axes]
    
    for idx, (method_name, importance_df) in enumerate(importance_dict.items()):
        ax = axes[idx]
        
        top_features = importance_df.head(top_n)
        
        ax.barh(range(len(top_features)), top_features['importance'].values, color='steelblue')
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'].values)
        ax.set_xlabel('Importance Score', fontsize=11)
        ax.set_title(f'{method_name} Feature Importance', fontsize=13, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def explain_predictions(model, X_test, y_test, texts, vectorizer, class_names, 
                       num_samples=5, method='lime'):
    """
    Explain multiple predictions.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: True labels
        texts: Original text data
        vectorizer: Text vectorizer
        class_names: List of class names
        num_samples: Number of samples to explain
        method: 'lime' or 'shap'
    """
    print(f"\n🔍 Explaining {num_samples} predictions using {method.upper()}...")
    
    if method == 'lime':
        explainer = LIMEExplainer(model, class_names, vectorizer)
        
        for i in range(min(num_samples, len(texts))):
            print(f"\n{'='*80}")
            print(f"Sample {i+1}:")
            print(f"Text: {texts[i][:200]}...")
            print(f"True Label: {class_names[y_test[i]]}")
            print(f"Predicted: {class_names[model.predict(X_test[i:i+1])[0]]}")
            print(f"{'='*80}")
            
            explanation = explainer.explain_instance(texts[i], num_features=10)
            
            # Print top features
            print("\nTop contributing words:")
            for word, weight in explanation.as_list()[:10]:
                print(f"  {word}: {weight:.4f}")
    
    elif method == 'shap':
        explainer = SHAPExplainer(model, X_test[:100])
        
        for i in range(min(num_samples, len(X_test))):
            print(f"\n{'='*80}")
            print(f"Sample {i+1}:")
            print(f"True Label: {class_names[y_test[i]]}")
            print(f"Predicted: {class_names[model.predict(X_test[i:i+1])[0]]}")
            print(f"{'='*80}")
            
            shap_values = explainer.explain_instance(X_test, i)
            print(f"SHAP values computed for sample {i+1}")
