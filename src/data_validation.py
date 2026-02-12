"""
Data Validation Module for Support Ticket Classification
This module contains functions for validating data quality and generating reports.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check for missing values in the dataframe.
    
    Args:
        df: Input dataframe
        
    Returns:
        DataFrame with missing value statistics
    """
    missing_stats = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Percentage': (df.isnull().sum() / len(df) * 100).values
    })
    
    missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values(
        'Missing_Percentage', ascending=False
    )
    
    return missing_stats


def check_duplicates(df: pd.DataFrame, subset: List[str] = None) -> Dict:
    """
    Check for duplicate records.
    
    Args:
        df: Input dataframe
        subset: Columns to check for duplicates
        
    Returns:
        Dictionary with duplicate statistics
    """
    total_duplicates = df.duplicated(subset=subset).sum()
    duplicate_percentage = (total_duplicates / len(df)) * 100
    
    return {
        'total_duplicates': total_duplicates,
        'duplicate_percentage': duplicate_percentage,
        'unique_records': len(df) - total_duplicates
    }


def validate_text_column(df: pd.DataFrame, column: str) -> Dict:
    """
    Validate text column for quality issues.
    
    Args:
        df: Input dataframe
        column: Name of text column to validate
        
    Returns:
        Dictionary with validation results
    """
    results = {}
    
    # Check for null/empty values
    null_count = df[column].isnull().sum()
    empty_count = (df[column].str.strip() == '').sum()
    
    # Check text length statistics
    text_lengths = df[column].str.len()
    
    # Check for very short texts (potential data quality issues)
    very_short = (text_lengths < 10).sum()
    
    results = {
        'null_count': null_count,
        'empty_count': empty_count,
        'very_short_count': very_short,
        'min_length': text_lengths.min(),
        'max_length': text_lengths.max(),
        'mean_length': text_lengths.mean(),
        'median_length': text_lengths.median()
    }
    
    return results


def check_class_balance(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """
    Check class balance for target variable.
    
    Args:
        df: Input dataframe
        target_column: Name of target column
        
    Returns:
        DataFrame with class distribution
    """
    class_dist = df[target_column].value_counts().reset_index()
    class_dist.columns = ['Class', 'Count']
    class_dist['Percentage'] = (class_dist['Count'] / len(df)) * 100
    
    # Calculate imbalance ratio
    max_count = class_dist['Count'].max()
    min_count = class_dist['Count'].min()
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"\n📊 Class Balance for '{target_column}':")
    print(class_dist.to_string(index=False))
    print(f"\n⚖️  Imbalance Ratio: {imbalance_ratio:.2f}:1")
    
    if imbalance_ratio > 3:
        print("⚠️  WARNING: Significant class imbalance detected!")
        print("   Consider using techniques like SMOTE, class weights, or stratified sampling.")
    
    return class_dist


def detect_outliers(df: pd.DataFrame, column: str, method: str = 'iqr') -> Tuple[pd.Series, int]:
    """
    Detect outliers in numerical column.
    
    Args:
        df: Input dataframe
        column: Name of numerical column
        method: Method to use ('iqr' or 'zscore')
        
    Returns:
        Tuple of (outlier mask, outlier count)
    """
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
    elif method == 'zscore':
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        outliers = z_scores > 3
    else:
        raise ValueError(f"Unknown method: {method}")
    
    outlier_count = outliers.sum()
    
    return outliers, outlier_count


def generate_data_quality_report(df: pd.DataFrame, text_column: str = 'Ticket Description', 
                                 target_columns: List[str] = None) -> Dict:
    """
    Generate comprehensive data quality report.
    
    Args:
        df: Input dataframe
        text_column: Name of text column
        target_columns: List of target column names
        
    Returns:
        Dictionary with complete quality report
    """
    print("=" * 80)
    print("📋 DATA QUALITY REPORT")
    print("=" * 80)
    
    report = {}
    
    # Basic statistics
    print(f"\n📊 Dataset Overview:")
    print(f"   Total Records: {len(df):,}")
    print(f"   Total Columns: {len(df.columns)}")
    print(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    report['basic_stats'] = {
        'total_records': len(df),
        'total_columns': len(df.columns),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024**2
    }
    
    # Missing values
    print(f"\n🔍 Missing Values:")
    missing_stats = check_missing_values(df)
    if len(missing_stats) > 0:
        print(missing_stats.to_string(index=False))
        report['missing_values'] = missing_stats.to_dict('records')
    else:
        print("   ✅ No missing values found!")
        report['missing_values'] = []
    
    # Duplicates
    print(f"\n🔄 Duplicate Records:")
    dup_stats = check_duplicates(df)
    print(f"   Total Duplicates: {dup_stats['total_duplicates']:,} ({dup_stats['duplicate_percentage']:.2f}%)")
    report['duplicates'] = dup_stats
    
    # Text column validation
    if text_column in df.columns:
        print(f"\n📝 Text Column Validation ('{text_column}'):")
        text_validation = validate_text_column(df, text_column)
        for key, value in text_validation.items():
            print(f"   {key}: {value}")
        report['text_validation'] = text_validation
    
    # Class balance for target columns
    if target_columns:
        report['class_balance'] = {}
        for target_col in target_columns:
            if target_col in df.columns:
                class_dist = check_class_balance(df, target_col)
                report['class_balance'][target_col] = class_dist.to_dict('records')
    
    print("\n" + "=" * 80)
    print("✅ Data Quality Report Complete!")
    print("=" * 80)
    
    return report


def validate_dataset(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """
    Validate that dataset has all required columns.
    
    Args:
        df: Input dataframe
        required_columns: List of required column names
        
    Returns:
        Boolean indicating if validation passed
    """
    missing_cols = set(required_columns) - set(df.columns)
    
    if missing_cols:
        print(f"❌ Validation Failed! Missing columns: {missing_cols}")
        return False
    
    print("✅ Dataset validation passed!")
    return True
