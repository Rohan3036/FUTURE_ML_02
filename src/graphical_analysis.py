import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import plot_tree
import joblib
import os
import sys

# Configure matplotlib for higher quality
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

def plot_correlation_network(df, save_path, threshold=0.15):
    """
    Plots a network graph of feature correlations.
    Nodes are features, edges represent significant correlations.
    """
    print("🕸️ Generating Correlation Network Graph...")
    
    # Select numerical and boolean columns, or encode categoricals
    df_encoded = df.copy()
    
    # Drop likely irrelevant high-cardinality columns for correlation
    drop_cols = ['Ticket ID', 'Ticket Description', 'Customer Name', 'Customer Email', 'Date of Purchase', 'processed_text']
    for col in drop_cols:
        if col in df_encoded.columns:
            df_encoded = df_encoded.drop(col, axis=1)
            
    le = LabelEncoder()
    for col in df_encoded.select_dtypes(include='object').columns:
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    
    # Calculate correlation matrix
    corr_matrix = df_encoded.corr().abs()
    
    # Create graph
    G = nx.Graph()
    
    # Add nodes
    for col in corr_matrix.columns:
        G.add_node(col)
        
    # Add edges for high correlations
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            col1 = corr_matrix.columns[i]
            col2 = corr_matrix.columns[j]
            corr_val = corr_matrix.iloc[i, j]
            
            if corr_val > threshold:
                G.add_edge(col1, col2, weight=corr_val)
                
    # Plot
    plt.figure(figsize=(14, 12))
    pos = nx.spring_layout(G, seed=42, k=0.15)  # k controls node spacing
    
    # Draw nodes
    # Color nodes by degree (centrality)
    degrees = dict(G.degree)
    node_sizes = [v * 100 + 500 for v in degrees.values()]
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='skyblue', alpha=0.8, edgecolors='white')
    
    # Draw edges with varying width and color based on correlation
    weights = [G[u][v]['weight'] for u,v in G.edges()]
    # Normalize weights for width
    widths = [w * 5 for w in weights]
    # Color map for edges
    nx.draw_networkx_edges(G, pos, width=widths, edge_color=weights, edge_cmap=plt.cm.Blues, alpha=0.6)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif', font_weight='bold')
    
    plt.title('Feature Correlation Network Graph', fontsize=18, fontweight='bold')
    plt.axis('off')
    
    # Add a custom legend for edge thickness
    plt.figtext(0.1, 0.05, "Edge dictionary: Thicker/Darker = Stronger Correlation", fontsize=10, style='italic')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved Correlation Network Graph to {save_path}")

def plot_decision_tree_visualization(model, save_path):
    """
    Plots a single decision tree from a Random Forest model.
    """
    print("🌳 Generating Decision Tree Visualization...")
    
    # Extract estimator
    estimator = None
    if hasattr(model, 'estimators_'):
        estimator = model.estimators_[0] # Take the first tree
    elif hasattr(model, 'tree_'):
        estimator = model
        
    if estimator:
        plt.figure(figsize=(24, 12))
        plot_tree(estimator, 
                 filled=True, 
                 rounded=True, 
                 max_depth=3, 
                 fontsize=11,
                 feature_names=None, # Using indices as feature names are complex in TF-IDF
                 impurity=False,
                 proportion=True)
                 
        plt.title('Decision Tree Visualization (First Estimator - Max Depth 3)', fontsize=18, fontweight='bold')
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved Decision Tree Visualization to {save_path}")
    else:
        print("⚠️ Model represents a black-box or non-tree structure (e.g., Logistic Regression). Skipping tree viz.")

def main():
    print("="*80)
    print("🎨 ADVANCED GRAPHICAL ANALYSIS")
    print("="*80)
    
    # 1. Load Data for Network Graph
    try:
        if os.path.exists('data/processed/processed_tickets.csv'):
            df = pd.read_csv('data/processed/processed_tickets.csv')
            print("✅ Loaded processed data")
        else:
            df = pd.read_csv('data/raw/customer_support_tickets.csv')
            print("✅ Loaded raw data")
            
        plot_correlation_network(df, 'visualizations/eda_plots/correlation_network.png')
        
    except Exception as e:
        print(f"❌ Failed to generate Network Graph: {e}")
        import traceback
        traceback.print_exc()

    # 2. Load Model for Decision Tree
    try:
        # Try loading Random Forest model if it exists
        # We usually save the *best* model. If the best model was LR, we might not have a tree.
        # But we trained RF in the script. Let's see if we saved it specifically or just the 'best'.
        # In train_models_robust, we checked: joblib.dump(best_model, ...)
        
        # We will try to load the Ticket Type classifier
        model = joblib.load('models/ticket_type_classifier.pkl')
        print(f"✅ Loaded model: {type(model).__name__}")
        
        plot_decision_tree_visualization(model, 'visualizations/model_performance/decision_tree.png')
        
    except Exception as e:
        print(f"❌ Failed to generate Decision Tree: {e}")

if __name__ == "__main__":
    main()
