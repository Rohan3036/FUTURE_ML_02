"""
Flask REST API for Support Ticket Classification
Provides endpoints for real-time ticket classification and batch predictions.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import extract_text_stats, extract_sentiment
from scipy.sparse import hstack

app = Flask(__name__)
CORS(app)

# Global variables for models
ticket_type_model = None
priority_model = None
vectorizer = None
scaler = None
model_metadata = {}


def load_models():
    """Load trained models and vectorizer."""
    global ticket_type_model, priority_model, vectorizer, scaler, model_metadata
    
    try:
        ticket_type_model = joblib.load('models/ticket_type_classifier.pkl')
        priority_model = joblib.load('models/priority_classifier.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        scaler = joblib.load('models/scaler.pkl')
        
        model_metadata = {
            'loaded_at': datetime.now().isoformat(),
            'ticket_type_model': str(type(ticket_type_model).__name__),
            'priority_model': str(type(priority_model).__name__),
            'status': 'ready'
        }
        
        print("✅ Models loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        model_metadata['status'] = 'error'
        model_metadata['error'] = str(e)
        return False


@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API information."""
    return jsonify({
        'name': 'Support Ticket Classification API',
        'version': '1.0.0',
        'status': 'running',
        'endpoints': {
            'GET /': 'API information',
            'GET /health': 'Health check',
            'GET /model/info': 'Model metadata',
            'POST /predict': 'Classify single ticket',
            'POST /predict_batch': 'Classify multiple tickets'
        }
    })


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': ticket_type_model is not None
    })


@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model metadata."""
    return jsonify(model_metadata)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict ticket type and priority for a single ticket.
    
    Request body:
    {
        "text": "I'm having an issue with my product..."
    }
    
    Response:
    {
        "ticket_type": "Technical issue",
        "priority": "High",
        "ticket_type_confidence": 0.85,
        "priority_confidence": 0.72,
        "processed_text": "issue product...",
        "timestamp": "2024-..."
    }
    """
    try:
        # Get request data
        data = request.get_json()
        
        if 'text' not in data:
            return jsonify({'error': 'Missing "text" field in request'}), 400
        
        ticket_text = data['text']
        
        # Preprocess text
        processed_text = preprocess_pipeline(ticket_text)
        
        # Vectorize (TF-IDF)
        X_tfidf = vectorizer.transform([processed_text])
        
        # Additional Features (Text Stats & Sentiment)
        text_stats = extract_text_stats([processed_text])
        sentiment_features = extract_sentiment([ticket_text])
        X_additional_raw = pd.concat([text_stats, sentiment_features], axis=1)
        
        # Scale Additional Features
        X_additional_scaled = scaler.transform(X_additional_raw.fillna(0))
        
        # Combine Features
        features = hstack([X_tfidf, X_additional_scaled])
        
        # Predict ticket type
        ticket_type_pred = ticket_type_model.predict(features)[0]
        ticket_type_proba = ticket_type_model.predict_proba(features)[0]
        ticket_type_confidence = float(np.max(ticket_type_proba))
        
        # Predict priority
        priority_pred = priority_model.predict(features)[0]
        priority_proba = priority_model.predict_proba(features)[0]
        priority_confidence = float(np.max(priority_proba))
        
        # Prepare response
        response = {
            'ticket_type': ticket_type_pred,
            'priority': priority_pred,
            'ticket_type_confidence': round(ticket_type_confidence, 4),
            'priority_confidence': round(priority_confidence, 4),
            'processed_text': processed_text[:100] + '...' if len(processed_text) > 100 else processed_text,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """
    Predict ticket type and priority for multiple tickets.
    
    Request body:
    {
        "tickets": [
            {"id": "1", "text": "Issue with product..."},
            {"id": "2", "text": "Billing question..."}
        ]
    }
    
    Response:
    {
        "predictions": [
            {
                "id": "1",
                "ticket_type": "Technical issue",
                "priority": "High",
                ...
            },
            ...
        ],
        "total_processed": 2,
        "timestamp": "2024-..."
    }
    """
    try:
        # Get request data
        data = request.get_json()
        
        if 'tickets' not in data:
            return jsonify({'error': 'Missing "tickets" field in request'}), 400
        
        tickets = data['tickets']
        predictions = []
        
        for ticket in tickets:
            if 'text' not in ticket:
                predictions.append({
                    'id': ticket.get('id', 'unknown'),
                    'error': 'Missing text field'
                })
                continue
            
            # Preprocess
            processed_text = preprocess_pipeline(ticket['text'])
            
            # Vectorize (TF-IDF)
            X_tfidf = vectorizer.transform([processed_text])
            
            # Additional Features (Text Stats & Sentiment)
            text_stats = extract_text_stats([processed_text])
            sentiment_features = extract_sentiment([ticket['text']])
            X_additional_raw = pd.concat([text_stats, sentiment_features], axis=1)
            
            # Scale Additional Features
            X_additional_scaled = scaler.transform(X_additional_raw.fillna(0))
            
            # Combine Features
            features = hstack([X_tfidf, X_additional_scaled])
            
            # Predict
            ticket_type_pred = ticket_type_model.predict(features)[0]
            ticket_type_proba = ticket_type_model.predict_proba(features)[0]
            ticket_type_confidence = float(np.max(ticket_type_proba))
            
            priority_pred = priority_model.predict(features)[0]
            priority_proba = priority_model.predict_proba(features)[0]
            priority_confidence = float(np.max(priority_proba))
            
            predictions.append({
                'id': ticket.get('id', 'unknown'),
                'ticket_type': ticket_type_pred,
                'priority': priority_pred,
                'ticket_type_confidence': round(ticket_type_confidence, 4),
                'priority_confidence': round(priority_confidence, 4)
            })
        
        response = {
            'predictions': predictions,
            'total_processed': len(predictions),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("🚀 Starting Support Ticket Classification API...")
    
    # Load models
    if load_models():
        print("✅ API ready to serve requests!")
        print("📡 Running on http://localhost:5000")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("❌ Failed to load models. Please train models first.")
        print("   Run: jupyter notebook notebooks/MASTER_PRESENTATION.ipynb")
