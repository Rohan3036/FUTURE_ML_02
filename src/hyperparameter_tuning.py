"""
Hyperparameter Tuning Module for Support Ticket Classification
This module provides utilities for automated hyperparameter optimization.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import make_scorer, f1_score
from typing import Dict, Any
import optuna
from optuna.samplers import TPESampler
import warnings

warnings.filterwarnings('ignore')


def grid_search_tuning(model, param_grid: Dict, X_train, y_train, cv=5, scoring='f1_weighted'):
    """
    Perform grid search hyperparameter tuning.
    
    Args:
        model: Model to tune
        param_grid: Dictionary of parameters to search
        X_train: Training features
        y_train: Training labels
        cv: Number of cross-validation folds
        scoring: Scoring metric
        
    Returns:
        Best model and results
    """
    print("🔧 Starting Grid Search...")
    print(f"   Parameter grid: {param_grid}")
    print(f"   CV folds: {cv}")
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\n✅ Grid Search Complete!")
    print(f"   Best Score: {grid_search.best_score_:.4f}")
    print(f"   Best Parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


def random_search_tuning(model, param_distributions: Dict, X_train, y_train, 
                        n_iter=50, cv=5, scoring='f1_weighted'):
    """
    Perform random search hyperparameter tuning.
    
    Args:
        model: Model to tune
        param_distributions: Dictionary of parameter distributions
        X_train: Training features
        y_train: Training labels
        n_iter: Number of iterations
        cv: Number of cross-validation folds
        scoring: Scoring metric
        
    Returns:
        Best model and results
    """
    print("🔧 Starting Random Search...")
    print(f"   Iterations: {n_iter}")
    print(f"   CV folds: {cv}")
    
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"\n✅ Random Search Complete!")
    print(f"   Best Score: {random_search.best_score_:.4f}")
    print(f"   Best Parameters: {random_search.best_params_}")
    
    return random_search.best_estimator_, random_search.best_params_, random_search.best_score_


class OptunaOptimizer:
    """Bayesian optimization using Optuna."""
    
    def __init__(self, model_class, X_train, y_train, X_val, y_val):
        """
        Initialize Optuna optimizer.
        
        Args:
            model_class: Model class to optimize
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
        """
        self.model_class = model_class
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_params = None
        self.best_score = None
    
    def objective_logistic_regression(self, trial):
        """Objective function for Logistic Regression."""
        params = {
            'C': trial.suggest_float('C', 0.01, 10.0, log=True),
            'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
            'solver': trial.suggest_categorical('solver', ['liblinear', 'saga']),
            'max_iter': 1000,
            'random_state': 42
        }
        
        model = self.model_class(**params)
        model.fit(self.X_train, self.y_train)
        score = f1_score(self.y_val, model.predict(self.X_val), average='weighted')
        
        return score
    
    def objective_random_forest(self, trial):
        """Objective function for Random Forest."""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'random_state': 42,
            'n_jobs': -1
        }
        
        model = self.model_class(**params)
        model.fit(self.X_train, self.y_train)
        score = f1_score(self.y_val, model.predict(self.X_val), average='weighted')
        
        return score
    
    def objective_xgboost(self, trial):
        """Objective function for XGBoost."""
        params = {
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': 42,
            'n_jobs': -1
        }
        
        model = self.model_class(**params)
        model.fit(self.X_train, self.y_train)
        score = f1_score(self.y_val, model.predict(self.X_val), average='weighted')
        
        return score
    
    def optimize(self, n_trials=50, model_type='logistic_regression'):
        """
        Run Bayesian optimization.
        
        Args:
            n_trials: Number of trials
            model_type: Type of model to optimize
            
        Returns:
            Best parameters and score
        """
        print(f"🔧 Starting Bayesian Optimization with Optuna...")
        print(f"   Model: {model_type}")
        print(f"   Trials: {n_trials}")
        
        # Select objective function
        if model_type == 'logistic_regression':
            objective = self.objective_logistic_regression
        elif model_type == 'random_forest':
            objective = self.objective_random_forest
        elif model_type == 'xgboost':
            objective = self.objective_xgboost
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42)
        )
        
        # Optimize
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        self.best_params = study.best_params
        self.best_score = study.best_value
        
        print(f"\n✅ Optimization Complete!")
        print(f"   Best Score: {self.best_score:.4f}")
        print(f"   Best Parameters: {self.best_params}")
        
        return self.best_params, self.best_score


def compare_hyperparameter_methods(model_class, param_grid, param_distributions,
                                   X_train, y_train, X_val, y_val):
    """
    Compare different hyperparameter tuning methods.
    
    Args:
        model_class: Model class to tune
        param_grid: Grid search parameters
        param_distributions: Random search parameters
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        
    Returns:
        Comparison results
    """
    results = {}
    
    # Grid Search
    print("\n" + "="*80)
    print("METHOD 1: GRID SEARCH")
    print("="*80)
    model_grid, params_grid, score_grid = grid_search_tuning(
        model_class(), param_grid, X_train, y_train
    )
    results['grid_search'] = {
        'model': model_grid,
        'params': params_grid,
        'score': score_grid
    }
    
    # Random Search
    print("\n" + "="*80)
    print("METHOD 2: RANDOM SEARCH")
    print("="*80)
    model_random, params_random, score_random = random_search_tuning(
        model_class(), param_distributions, X_train, y_train, n_iter=50
    )
    results['random_search'] = {
        'model': model_random,
        'params': params_random,
        'score': score_random
    }
    
    # Bayesian Optimization
    print("\n" + "="*80)
    print("METHOD 3: BAYESIAN OPTIMIZATION (OPTUNA)")
    print("="*80)
    optimizer = OptunaOptimizer(model_class, X_train, y_train, X_val, y_val)
    params_optuna, score_optuna = optimizer.optimize(n_trials=50)
    results['bayesian'] = {
        'params': params_optuna,
        'score': score_optuna
    }
    
    # Summary
    print("\n" + "="*80)
    print("HYPERPARAMETER TUNING COMPARISON")
    print("="*80)
    print(f"Grid Search Score:     {score_grid:.4f}")
    print(f"Random Search Score:   {score_random:.4f}")
    print(f"Bayesian Opt Score:    {score_optuna:.4f}")
    print("="*80)
    
    return results
