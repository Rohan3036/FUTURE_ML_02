"""
Model Training and Evaluation Module for Support Ticket Classification
This module contains functions for training and evaluating ML models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from scipy.sparse import hstack
import joblib


def train_classifier(X_train, y_train, model_type='logistic_regression', **kwargs):
    """
    Train a classification model.
    
    Args:
        X_train: Training features
        y_train: Training labels
        model_type (str): Type of model to train
        **kwargs: Additional parameters for the model
        
    Returns:
        Trained model
    """
    print(f"🔧 Training {model_type}...")
    
    if model_type == 'naive_bayes':
        model = MultinomialNB(**kwargs)
    elif model_type == 'logistic_regression':
        # specific defaults for LR
        params = {'max_iter': 1000, 'random_state': 42}
        params.update(kwargs)
        model = LogisticRegression(**params)
    elif model_type == 'random_forest':
        params = {'n_estimators': 100, 'random_state': 42}
        params.update(kwargs)
        model = RandomForestClassifier(**params)
    elif model_type == 'svm':
        params = {'kernel': 'linear', 'random_state': 42}
        params.update(kwargs)
        model = SVC(**params)
    elif model_type == 'gradient_boosting':
        params = {'n_estimators': 100, 'random_state': 42}
        params.update(kwargs)
        model = GradientBoostingClassifier(**params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.fit(X_train, y_train)
    print(f"✅ {model_type} trained successfully!")
    
    return model



def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    Evaluate a trained model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        model_name (str): Name of the model for display
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0)
    }
    
    print(f"\n📊 {model_name} Performance:")
    print(f"   Accuracy: {metrics['accuracy']:.4f}")
    print(f"   Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"   Recall (weighted): {metrics['recall_weighted']:.4f}")
    print(f"   F1-Score (weighted): {metrics['f1_weighted']:.4f}")
    
    return metrics, y_pred


def plot_confusion_matrix(y_true, y_pred, labels=None, title='Confusion Matrix', save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        title (str): Plot title
        save_path (str): Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_classification_report(y_true, y_pred, labels=None, title='Classification Report', save_path=None):
    """
    Plot classification report as heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        title (str): Plot title
        save_path (str): Path to save the plot
    """
    from sklearn.metrics import classification_report
    
    # Get classification report as dict
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    
    # Convert to dataframe
    df_report = pd.DataFrame(report).transpose()
    df_report = df_report.iloc[:-3, :-1]  # Remove avg rows and support column for visualization
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(df_report, annot=True, fmt='.3f', cmap='RdYlGn', 
                vmin=0, vmax=1, cbar_kws={'label': 'Score'})
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Class', fontsize=12)
    plt.xlabel('Metric', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def compare_models(models_dict, X_test, y_test):
    """
    Compare multiple models.
    
    Args:
        models_dict (dict): Dictionary of {model_name: model}
        X_test: Test features
        y_test: Test labels
        
    Returns:
        pd.DataFrame: Comparison results
    """
    results = []
    
    for name, model in models_dict.items():
        metrics, _ = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)
    
    results_df = pd.DataFrame(results)
    return results_df


def plot_model_comparison(results_df, save_path=None):
    """
    Plot model comparison.
    
    Args:
        results_df (pd.DataFrame): Results from compare_models
        save_path (str): Path to save the plot
    """
    metrics_to_plot = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        data = results_df.sort_values(metric, ascending=False)
        
        bars = ax.barh(data['model_name'], data[metric], 
                       color=sns.color_palette('viridis', len(data)), 
                       edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f'{width:.3f}', ha='left', va='center', fontweight='bold')
        
        ax.set_xlabel('Score', fontsize=11)
        ax.set_title(metric.replace('_', ' ').title(), fontsize=13, fontweight='bold')
        ax.set_xlim(0, 1.0)
        ax.grid(axis='x', alpha=0.3)
    
    plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def save_model(model, vectorizer, filepath_model, filepath_vectorizer):
    """
    Save trained model and vectorizer.
    
    Args:
        model: Trained model
        vectorizer: Fitted vectorizer
        filepath_model (str): Path to save model
        filepath_vectorizer (str): Path to save vectorizer
    """
    joblib.dump(model, filepath_model)
    joblib.dump(vectorizer, filepath_vectorizer)
    print(f"✅ Model saved to {filepath_model}")
    print(f"✅ Vectorizer saved to {filepath_vectorizer}")


def load_model(filepath_model, filepath_vectorizer):
    """
    Load trained model and vectorizer.
    
    Args:
        filepath_model (str): Path to model file
        filepath_vectorizer (str): Path to vectorizer file
        
    Returns:
        tuple: (model, vectorizer)
    """
    model = joblib.load(filepath_model)
    vectorizer = joblib.load(filepath_vectorizer)
    print(f"✅ Model loaded from {filepath_model}")
    print(f"✅ Vectorizer loaded from {filepath_vectorizer}")
    return model, vectorizer
