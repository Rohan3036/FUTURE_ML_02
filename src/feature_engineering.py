"""
Feature Engineering Module for Support Ticket Classification
This module contains functions for extracting features from text data.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from textblob import TextBlob


def create_tfidf_features(texts, max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95):
    """
    Create TF-IDF features from text data.
    
    Args:
        texts (list): List of text documents
        max_features (int): Maximum number of features
        ngram_range (tuple): N-gram range for feature extraction
        min_df (int): Minimum document frequency
        max_df (float): Maximum document frequency
        
    Returns:
        tuple: (feature_matrix, vectorizer)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        strip_accents='unicode',
        lowercase=True
    )
    
    features = vectorizer.fit_transform(texts)
    
    print(f"✅ Created TF-IDF features: {features.shape}")
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return features, vectorizer


def create_bow_features(texts, max_features=5000, ngram_range=(1, 2)):
    """
    Create Bag of Words features from text data.
    
    Args:
        texts (list): List of text documents
        max_features (int): Maximum number of features
        ngram_range (tuple): N-gram range for feature extraction
        
    Returns:
        tuple: (feature_matrix, vectorizer)
    """
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        strip_accents='unicode',
        lowercase=True
    )
    
    features = vectorizer.fit_transform(texts)
    
    print(f"✅ Created BoW features: {features.shape}")
    
    return features, vectorizer


def extract_text_stats(texts):
    """
    Extract statistical features from text.
    
    Args:
        texts (list or pd.Series): Collection of texts
        
    Returns:
        pd.DataFrame: DataFrame with text statistics
    """
    stats = pd.DataFrame()
    
    # Convert to list if Series
    if isinstance(texts, pd.Series):
        texts = texts.tolist()
    
    # Text length
    stats['text_length'] = [len(str(text)) for text in texts]
    
    # Word count
    stats['word_count'] = [len(str(text).split()) for text in texts]
    
    # Average word length
    stats['avg_word_length'] = [
        np.mean([len(word) for word in str(text).split()]) if len(str(text).split()) > 0 else 0
        for text in texts
    ]
    
    # Unique word count
    stats['unique_words'] = [len(set(str(text).split())) for text in texts]
    
    # Uppercase count
    stats['uppercase_count'] = [sum(1 for c in str(text) if c.isupper()) for text in texts]
    
    # Punctuation count
    stats['punctuation_count'] = [sum(1 for c in str(text) if c in '.,!?;:') for text in texts]
    
    print(f"✅ Extracted text statistics: {stats.shape}")
    
    return stats


def extract_sentiment(texts):
    """
    Extract sentiment features using TextBlob.
    
    Args:
        texts (list or pd.Series): Collection of texts
        
    Returns:
        pd.DataFrame: DataFrame with sentiment scores
    """
    sentiments = pd.DataFrame()
    
    # Convert to list if Series
    if isinstance(texts, pd.Series):
        texts = texts.tolist()
    
    polarities = []
    subjectivities = []
    
    for text in texts:
        try:
            blob = TextBlob(str(text))
            polarities.append(blob.sentiment.polarity)
            subjectivities.append(blob.sentiment.subjectivity)
        except:
            polarities.append(0.0)
            subjectivities.append(0.0)
    
    sentiments['sentiment_polarity'] = polarities
    sentiments['sentiment_subjectivity'] = subjectivities
    
    print(f"✅ Extracted sentiment features: {sentiments.shape}")
    
    return sentiments


def extract_urgency_features(texts):
    """
    Extract urgency-related features from text.
    
    Args:
        texts (list or pd.Series): Collection of texts
        
    Returns:
        pd.DataFrame: DataFrame with urgency features
    """
    urgency_df = pd.DataFrame()
    
    # Convert to list if Series
    if isinstance(texts, pd.Series):
        texts = texts.tolist()
    
    # Urgency keywords
    urgency_keywords = ['urgent', 'asap', 'immediately', 'critical', 'emergency', 'help', 'issue', 'problem']
    
    # Count urgency keywords
    urgency_df['urgency_keyword_count'] = [
        sum(1 for keyword in urgency_keywords if keyword in str(text).lower())
        for text in texts
    ]
    
    # Has exclamation marks
    urgency_df['has_exclamation'] = [1 if '!' in str(text) else 0 for text in texts]
    
    # Has question marks
    urgency_df['has_question'] = [1 if '?' in str(text) else 0 for text in texts]
    
    print(f"✅ Extracted urgency features: {urgency_df.shape}")
    
    return urgency_df


def create_feature_matrix(df, text_column='processed_text', include_metadata=True):
    """
    Create complete feature matrix combining all features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        text_column (str): Name of column containing preprocessed text
        include_metadata (bool): Whether to include metadata features
        
    Returns:
        tuple: (X_tfidf, X_additional, vectorizer)
    """
    print("🔧 Creating feature matrix...")
    
    # TF-IDF features
    X_tfidf, vectorizer = create_tfidf_features(df[text_column])
    
    # Additional features
    additional_features = []
    
    # Text statistics
    text_stats = extract_text_stats(df[text_column])
    additional_features.append(text_stats)
    
    # Sentiment features
    sentiment_features = extract_sentiment(df[text_column])
    additional_features.append(sentiment_features)
    
    # Urgency features
    urgency_features = extract_urgency_features(df[text_column])
    additional_features.append(urgency_features)
    
    # Metadata features if requested
    if include_metadata:
        metadata_cols = []
        if 'Customer Age' in df.columns:
            metadata_cols.append('Customer Age')
        
        if metadata_cols:
            metadata_df = df[metadata_cols].fillna(df[metadata_cols].median())
            additional_features.append(metadata_df)
    
    # Combine all additional features
    X_additional = pd.concat(additional_features, axis=1)
    
    print(f"✅ Feature matrix created!")
    print(f"   TF-IDF features: {X_tfidf.shape}")
    print(f"   Additional features: {X_additional.shape}")
    
    return X_tfidf, X_additional, vectorizer
