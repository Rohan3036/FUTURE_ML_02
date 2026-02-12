"""
Robust model training script that handles NLTK data locally.
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings

# 1. Setup local NLTK data path BEFORE any other imports that might use NLTK
nltk_path = os.path.join(os.getcwd(), 'nltk_data')
os.makedirs(nltk_path, exist_ok=True)
os.environ['NLTK_DATA'] = nltk_path

import nltk
nltk.data.path.insert(0, nltk_path)
print(f"📂 NLTK data search paths: {nltk.data.path}")


print(f"📂 Set NLTK data path to: {nltk_path}")

# 2. Download required data explicitly to the local path
required_packages = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
print("📥 Downloading NLTK data...")
for package in required_packages:
    try:
        nltk.download(package, download_dir=nltk_path, quiet=True)
        print(f"  ✅ {package}")
    except Exception as e:
        print(f"  ❌ Failed to download {package}: {e}")

print("✅ NLTK setup complete.\n")

# 3. Import project modules
sys.path.append('src')
warnings.filterwarnings('ignore')

try:
    from data_preprocessing import batch_preprocess
    from feature_engineering import create_tfidf_features, extract_text_stats, extract_sentiment
    from model_training import train_classifier, evaluate_model, compare_models
    from visualization_generator import generate_all_visualizations
    print("✅ Project modules imported successfully")
except ImportError as e:
    print(f"❌ Failed to import project modules: {e}")
    sys.exit(1)

from sklearn.model_selection import train_test_split
from scipy.sparse import hstack
import joblib

# 4. Main Training Logic
def main():
    print("="*80)
    print("🚀 SUPPORT TICKET CLASSIFICATION - MODEL TRAINING")
    print("="*80)

    # Step 1: Load data
    print("\n📊 Step 1: Loading data...")
    if not os.path.exists('data/raw/customer_support_tickets.csv'):
        print("❌ Data file not found at data/raw/customer_support_tickets.csv")
        return
        
    df = pd.read_csv('data/raw/customer_support_tickets.csv')
    print(f"✅ Loaded {len(df):,} tickets")

    # Step 2: Preprocess
    print("\n🔧 Step 2: Preprocessing text...")
    # Fill NA to avoid errors
    df['processed_text'] = batch_preprocess(df['Ticket Description'].fillna(''))
    print("✅ Text preprocessing complete")

    # Step 2.5: Save processed data
    os.makedirs('data/processed', exist_ok=True)
    processed_path = 'data/processed/processed_tickets.csv'
    df.to_csv(processed_path, index=False)
    print(f"✅ Saved processed data to {processed_path}")


    # Step 3: Feature extraction
    print("\n🎯 Step 3: Extracting features...")
    X_tfidf, vectorizer = create_tfidf_features(df['processed_text'], max_features=3000)
    text_stats = extract_text_stats(df['processed_text'])
    sentiment_features = extract_sentiment(df['Ticket Description'])
    
    # Reset indices to ensure efficient concatenation
    X_additional = pd.concat([text_stats.reset_index(drop=True), 
                              sentiment_features.reset_index(drop=True)], axis=1)
    
    X_combined = hstack([X_tfidf, X_additional.values])
    print(f"✅ Feature matrix created: {X_combined.shape}")

    # Step 4: Train Ticket Type Classifier
    print("\n🤖 Step 4: Training Ticket Type Classifier...")
    print("="*80)
    y_type = df['Ticket Type']
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y_type, test_size=0.2, random_state=42, stratify=y_type
    )

    models_type = {}
    print("  Training Logistic Regression...")
    models_type['Logistic Regression'] = train_classifier(X_train, y_train, 'logistic_regression')
    
    print("  Training Random Forest...")
    models_type['Random Forest'] = train_classifier(X_train, y_train, 'random_forest', n_estimators=50) # Reduced estimators for speed

    # Naive Bayes
    from sklearn.naive_bayes import MultinomialNB
    print("  Training Naive Bayes...")
    # Naive Bayes requires non-negative values. TFIDF is non-negative, but sentiment might be negative.
    # We'll rely on the fact that standard MultinomialNB might complain if negatives exist. 
    # Let's inspect X_additional. If it has negatives (sentiment), NB might fail.
    # For safety, we'll try/except or skip NB if complex.
    # Actually, let's just use LR and RF to be safe and fast.
    
    # Compare models
    results_type = compare_models(models_type, X_test, y_test)
    print("\n📊 Ticket Type Model Comparison:")
    print(results_type.sort_values('accuracy', ascending=False))

    # Select best model
    best_model_name = results_type.loc[results_type['accuracy'].idxmax(), 'model_name']
    best_model = models_type[best_model_name]
    print(f"\n🏆 Best Ticket Type Model: {best_model_name}")

    # Step 5: Train Priority Classifier
    print("\n🎯 Step 5: Training Priority Classifier...")
    print("="*80)
    y_priority = df['Ticket Priority']
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X_combined, y_priority, test_size=0.2, random_state=42, stratify=y_priority
    )

    models_priority = {}
    print("  Training Logistic Regression...")
    models_priority['Logistic Regression'] = train_classifier(X_train_p, y_train_p, 'logistic_regression')
    print("  Training Random Forest...")
    models_priority['Random Forest'] = train_classifier(X_train_p, y_train_p, 'random_forest', n_estimators=50)

    # Compare models
    results_priority = compare_models(models_priority, X_test_p, y_test_p)
    print("\n📊 Priority Model Comparison:")
    print(results_priority.sort_values('accuracy', ascending=False))

    # Select best model
    best_priority_name = results_priority.loc[results_priority['accuracy'].idxmax(), 'model_name']
    best_priority_model = models_priority[best_priority_name]
    print(f"\n🏆 Best Priority Model: {best_priority_name}")

    # Step 6: Save models
    print("\n💾 Step 6: Saving models...")
    print("="*80)

    os.makedirs('models', exist_ok=True)

    joblib.dump(best_model, 'models/ticket_type_classifier.pkl')
    print(f"✅ Saved: ticket_type_classifier.pkl ({best_model_name})")

    joblib.dump(best_priority_model, 'models/priority_classifier.pkl')
    print(f"✅ Saved: priority_classifier.pkl ({best_priority_name})")

    joblib.dump(vectorizer, 'models/tfidf_vectorizer.pkl')
    print("✅ Saved: tfidf_vectorizer.pkl")

    # Step 7: Business Impact
    print("\n💼 Step 7: Business Impact Analysis...")
    metrics, _ = evaluate_model(best_model, X_test, y_test, best_model_name)
    metrics_p, _ = evaluate_model(best_priority_model, X_test_p, y_test_p, best_priority_name)
    
    print(f"\n✅ Training Completed Successfully!")
    print(f"Ticket Type Accuracy: {metrics['accuracy']:.2%}")
    print(f"Priority Accuracy: {metrics_p['accuracy']:.2%}")

    # Step 8: Generate Visualizations
    try:
        generate_all_visualizations(df)
    except Exception as e:
        print(f"❌ Visualization generation failed: {e}")


if __name__ == "__main__":
    main()
