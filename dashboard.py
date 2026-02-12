"""
Streamlit Dashboard for Support Ticket Classification
Interactive web interface for ticket classification and analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import extract_text_stats, extract_sentiment
from scipy.sparse import hstack

# Page configuration
st.set_page_config(
    page_title="Support Ticket Classifier",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models."""
    try:
        ticket_type_model = joblib.load('models/ticket_type_classifier.pkl')
        priority_model = joblib.load('models/priority_classifier.pkl')
        vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
        scaler = joblib.load('models/scaler.pkl')
        return ticket_type_model, priority_model, vectorizer, scaler, True
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, False


def predict_ticket(text, ticket_type_model, priority_model, vectorizer, scaler):
    """Predict ticket type and priority."""
    # Preprocess
    processed_text = preprocess_pipeline(text)
    
    # Vectorize (TF-IDF)
    X_tfidf = vectorizer.transform([processed_text])
    
    # Additional Features (Text Stats & Sentiment)
    text_stats = extract_text_stats([processed_text])
    sentiment_features = extract_sentiment([text])
    X_additional_raw = pd.concat([text_stats, sentiment_features], axis=1)
    
    # Scale Additional Features
    X_additional_scaled = scaler.transform(X_additional_raw.fillna(0))
    
    # Combine Features
    features = hstack([X_tfidf, X_additional_scaled])
    
    # Predict ticket type
    ticket_type = ticket_type_model.predict(features)[0]
    ticket_type_proba = ticket_type_model.predict_proba(features)[0]
    ticket_type_confidence = np.max(ticket_type_proba)
    
    # Predict priority
    priority = priority_model.predict(features)[0]
    priority_proba = priority_model.predict_proba(features)[0]
    priority_confidence = np.max(priority_proba)
    
    return {
        'ticket_type': ticket_type,
        'ticket_type_confidence': ticket_type_confidence,
        'ticket_type_proba': ticket_type_proba,
        'priority': priority,
        'priority_confidence': priority_confidence,
        'priority_proba': priority_proba,
        'processed_text': processed_text
    }


def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<p class="main-header">🎫 Support Ticket Classifier</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load models
    ticket_type_model, priority_model, vectorizer, scaler, models_loaded = load_models()
    
    if not models_loaded:
        st.error("⚠️ Models not found! Please train the models first.")
        st.info("Run the MASTER_PRESENTATION.ipynb notebook to train and save models.")
        return
    
    # Sidebar
    st.sidebar.title("📋 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🔮 Single Prediction", "📊 Batch Prediction", "📈 Analytics"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About**
    
    This dashboard provides an interactive interface for classifying support tickets using machine learning.
    
    **Features:**
    - Real-time ticket classification
    - Batch predictions
    - Confidence scores
    - Analytics dashboard
    """)
    
    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔮 Single Prediction":
        show_single_prediction_page(ticket_type_model, priority_model, vectorizer, scaler)
    elif page == "📊 Batch Prediction":
        show_batch_prediction_page(ticket_type_model, priority_model, vectorizer, scaler)
    elif page == "📈 Analytics":
        show_analytics_page()


def show_home_page():
    """Display home page."""
    st.header("Welcome to the Support Ticket Classifier! 👋")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🔮 Single Prediction
        Classify individual support tickets in real-time.
        - Enter ticket description
        - Get instant classification
        - View confidence scores
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Batch Prediction
        Process multiple tickets at once.
        - Upload CSV file
        - Bulk classification
        - Download results
        """)
    
    with col3:
        st.markdown("""
        ### 📈 Analytics
        View model performance and insights.
        - Model metrics
        - Visualizations
        - Business impact
        """)
    
    st.markdown("---")
    
    st.subheader("📌 Quick Stats")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", "75%+", "Type Classification")
    with col2:
        st.metric("Priority Accuracy", "71%+", "Priority Prediction")
    with col3:
        st.metric("Time Saved", "95%", "vs Manual Processing")
    with col4:
        st.metric("Cost Savings", "$6,700+", "Estimated Annual")


def show_single_prediction_page(ticket_type_model, priority_model, vectorizer, scaler):
    """Display single prediction page."""
    st.header("🔮 Single Ticket Prediction")
    
    # Input
    ticket_text = st.text_area(
        "Enter Ticket Description:",
        height=150,
        placeholder="Example: I'm having trouble logging into my account. The password reset link doesn't work..."
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        predict_button = st.button("🚀 Classify Ticket", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.rerun()
    
    if predict_button and ticket_text:
        with st.spinner("Analyzing ticket..."):
            result = predict_ticket(ticket_text, ticket_type_model, priority_model, vectorizer, scaler)
        
        st.success("✅ Classification Complete!")
        
        # Results
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🎯 Ticket Type")
            st.markdown(f"<h2 style='color: #1f77b4;'>{result['ticket_type']}</h2>", unsafe_allow_html=True)
            st.progress(result['ticket_type_confidence'])
            st.caption(f"Confidence: {result['ticket_type_confidence']:.2%}")
        
        with col2:
            st.markdown("### ⚡ Priority")
            priority_color = {
                'Critical': '#d62728',
                'High': '#ff7f0e',
                'Medium': '#2ca02c',
                'Low': '#7f7f7f'
            }.get(result['priority'], '#1f77b4')
            
            st.markdown(f"<h2 style='color: {priority_color};'>{result['priority']}</h2>", unsafe_allow_html=True)
            st.progress(result['priority_confidence'])
            st.caption(f"Confidence: {result['priority_confidence']:.2%}")
        
        # Processed text
        with st.expander("📝 View Preprocessed Text"):
            st.code(result['processed_text'])


def show_batch_prediction_page(ticket_type_model, priority_model, vectorizer, scaler):
    """Display batch prediction page."""
    st.header("📊 Batch Ticket Prediction")
    
    st.info("Upload any CSV file. You can then select which column contains the ticket descriptions.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            st.subheader("📄 Uploaded Data Preview")
            st.dataframe(df.head())
            
            # Column selection
            st.subheader("⚙️ Configuration")
            column_options = df.columns.tolist()
            text_column = st.selectbox(
                "Select column containing ticket descriptions:",
                options=column_options,
                index=column_options.index('text') if 'text' in column_options else 0
            )
            
            if st.button("🚀 Process All Tickets"):
                with st.spinner(f"Processing {len(df)} tickets..."):
                    results = []
                    
                    progress_bar = st.progress(0)
                    for idx, row in df.iterrows():
                        ticket_text = str(row[text_column])
                        result = predict_ticket(ticket_text, ticket_type_model, priority_model, vectorizer, scaler)
                        results.append({
                            'Original_Text': ticket_text[:100] + '...' if len(ticket_text) > 100 else ticket_text,
                            'Ticket_Type': result['ticket_type'],
                            'Type_Confidence': f"{result['ticket_type_confidence']:.2%}",
                            'Priority': result['priority'],
                            'Priority_Confidence': f"{result['priority_confidence']:.2%}"
                        })
                        progress_bar.progress((idx + 1) / len(df))
                
                results_df = pd.DataFrame(results)
                
                st.success(f"✅ Processed {len(results_df)} tickets!")
                
                st.subheader("📊 Results")
                st.dataframe(results_df)
                
                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name=f"ticket_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"Error processing file: {e}")


def show_analytics_page():
    """Display analytics page."""
    st.header("📈 Model Analytics")
    
    st.info("Analytics dashboard showing model performance and insights.")
    
    # Model performance metrics
    st.subheader("🎯 Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Ticket Type Classification")
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [0.752, 0.74, 0.75, 0.74]
        }
        st.table(pd.DataFrame(metrics_data))
    
    with col2:
        st.markdown("#### Priority Prediction")
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [0.713, 0.70, 0.71, 0.70]
        }
        st.table(pd.DataFrame(metrics_data))
    
    # Business impact
    st.subheader("💼 Business Impact")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Time Saved", "268 hours", "95% reduction")
    with col2:
        st.metric("Cost Savings", "$6,700+", "Annual estimate")
    with col3:
        st.metric("Tickets Processed", "8,469", "In dataset")


if __name__ == '__main__':
    main()
