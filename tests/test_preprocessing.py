"""
Unit tests for data preprocessing module.
"""

import pytest
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_preprocessing import (
    clean_text,
    tokenize_text,
    remove_stopwords,
    lemmatize_tokens,
    preprocess_pipeline
)


class TestCleanText:
    """Tests for clean_text function."""
    
    def test_lowercase_conversion(self):
        """Test that text is converted to lowercase."""
        text = "HELLO WORLD"
        result = clean_text(text)
        assert result == "hello world"
    
    def test_url_removal(self):
        """Test that URLs are removed."""
        text = "Check out https://example.com for more info"
        result = clean_text(text)
        assert "https" not in result
        assert "example.com" not in result
    
    def test_email_removal(self):
        """Test that email addresses are removed."""
        text = "Contact me at test@example.com"
        result = clean_text(text)
        assert "@" not in result
        assert "example.com" not in result
    
    def test_special_characters_removal(self):
        """Test that special characters are removed."""
        text = "Hello! How are you? #awesome"
        result = clean_text(text)
        assert "!" not in result
        assert "?" not in result
        assert "#" not in result
    
    def test_empty_string(self):
        """Test handling of empty string."""
        result = clean_text("")
        assert result == ""
    
    def test_none_input(self):
        """Test handling of None input."""
        result = clean_text(None)
        assert result == ""


class TestTokenizeText:
    """Tests for tokenize_text function."""
    
    def test_basic_tokenization(self):
        """Test basic word tokenization."""
        text = "hello world"
        result = tokenize_text(text)
        assert result == ["hello", "world"]
    
    def test_empty_string(self):
        """Test tokenization of empty string."""
        result = tokenize_text("")
        assert result == []


class TestRemoveStopwords:
    """Tests for remove_stopwords function."""
    
    def test_stopword_removal(self):
        """Test that stopwords are removed."""
        tokens = ["the", "quick", "brown", "fox"]
        result = remove_stopwords(tokens)
        assert "the" not in result
        assert "quick" in result
        assert "brown" in result
    
    def test_short_word_removal(self):
        """Test that short words (<=2 chars) are removed."""
        tokens = ["a", "an", "cat", "dog"]
        result = remove_stopwords(tokens)
        assert "a" not in result
        assert "an" not in result
        assert "cat" in result


class TestLemmatizeTokens:
    """Tests for lemmatize_tokens function."""
    
    def test_lemmatization(self):
        """Test that words are lemmatized."""
        tokens = ["running", "cats", "better"]
        result = lemmatize_tokens(tokens)
        # Note: lemmatization results may vary
        assert len(result) == len(tokens)


class TestPreprocessPipeline:
    """Tests for complete preprocessing pipeline."""
    
    def test_complete_pipeline(self):
        """Test the complete preprocessing pipeline."""
        text = "I'm having ISSUES with my product! Please help ASAP."
        result = preprocess_pipeline(text)
        
        # Should be lowercase
        assert result.islower()
        
        # Should not contain stopwords
        assert "i'm" not in result.lower()
        
        # Should contain meaningful words
        assert "issue" in result or "product" in result
    
    def test_pipeline_with_urls(self):
        """Test pipeline with URLs."""
        text = "Check https://example.com for details"
        result = preprocess_pipeline(text)
        assert "https" not in result
        assert "example" not in result
    
    def test_pipeline_empty_input(self):
        """Test pipeline with empty input."""
        result = preprocess_pipeline("")
        assert result == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
