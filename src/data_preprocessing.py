"""
Data Preprocessing Module for Support Ticket Classification
This module contains functions for cleaning and preprocessing text data.
Refactored to be robust against missing NLTK data.
"""

import re
import string
import os

# Use PorterStemmer which is algorithmic and doesn't require download
from nltk.stem import PorterStemmer

# Initialize stemmer
stemmer = PorterStemmer()

# Fallback stopwords list
FALLBACK_STOPWORDS = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 
    'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', 
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 
    'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 
    'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
])

def get_stopwords():
    """Get stopwords from NLTK or fallback."""
    try:
        from nltk.corpus import stopwords
        try:
            return set(stopwords.words('english'))
        except LookupError:
            return FALLBACK_STOPWORDS
    except ImportError:
        return FALLBACK_STOPWORDS

STOPWORDS = get_stopwords()

def clean_text(text):
    """
    Clean text by removing special characters, numbers, and extra spaces.
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def tokenize_text(text):
    """
    Tokenize text using regex to avoid NLTK dependency.
    """
    if not text:
        return []
    # Simple regex tokenizer (splits on whitespace)
    return text.split()

def remove_stopwords(tokens):
    """
    Remove stopwords from tokens.
    """
    return [token for token in tokens if token not in STOPWORDS and len(token) > 2]

def lemmatize_tokens(tokens):
    """
    Apply stemming instead of lemmatization to avoid WordNet dependency.
    Function name kept as lemmatize_tokens for compatibility.
    """
    return [stemmer.stem(token) for token in tokens]

def preprocess_pipeline(text):
    """
    Complete preprocessing pipeline.
    """
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned)
    no_stop = remove_stopwords(tokens)
    lemmatized = lemmatize_tokens(no_stop)
    return ' '.join(lemmatized)

def batch_preprocess(text_series):
    """
    Apply preprocessing to a pandas Series.
    """
    return text_series.apply(preprocess_pipeline)

if __name__ == "__main__":
    # Test
    sample = "The quick brown fox jumps over the lazy dog! Email me at test@example.com"
    print(preprocess_pipeline(sample))
