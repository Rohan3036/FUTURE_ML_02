import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os
from pathlib import Path

# Path setup
cwd = Path.cwd()
notebook_path = cwd / 'notebooks' / 'MASTER_PRESENTATION.ipynb'
output_path = cwd / 'notebooks' / 'MASTER_PRESENTATION_EXECUTED.ipynb'

print(f"Reading notebook from {notebook_path}")

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Fix Cell 2 (Imports)
for cell in nb.cells:
    if 'from scipy.sparse import hstack' in cell.source:
        cell.source = cell.source.replace(
            'from scipy.sparse import hstack',
            'from scipy.sparse import hstack\nfrom sklearn.preprocessing import MinMaxScaler'
        )
        print("Updated imports cell.")
        break

# Fix Cell 5 (Feature Extraction)
for cell in nb.cells:
    if 'X_additional.values' in cell.source:
        cell.source = cell.source.replace(
            'X_additional = pd.concat([text_stats, sentiment_features], axis=1)\nX_combined = hstack([X_tfidf, X_additional.values])',
            'X_additional = pd.concat([text_stats, sentiment_features], axis=1)\nscaler = MinMaxScaler()\nX_additional_scaled = scaler.fit_transform(X_additional.fillna(0))\nimport joblib\njoblib.dump(scaler, "../models/scaler.pkl")\nX_combined = hstack([X_tfidf, X_additional_scaled])'
        )
        print("Updated feature extraction cell.")
        break

# Execute the notebook
ep = ExecutePreprocessor(timeout=600, kernel_name='python3')

try:
    print("Executing notebook... this may take a while.")
    ep.preprocess(nb, {'metadata': {'path': str(cwd / 'notebooks')}})
    print("Successfully executed notebook.")
except Exception as e:
    print(f"Error executing notebook: {e}")
    # Don't raise, we want to save what we have

# Save the executed notebook
with open(output_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f"Saved executed notebook to {output_path}")
