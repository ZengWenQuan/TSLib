import pandas as pd
import os

data_path = './dataset/specData/val'
feature_file = os.path.join(data_path, 'feature.feather')
label_file = os.path.join(data_path, 'labels.csv')

print(f"Checking data in {data_path}...")

# Check labels (CSV is easy)
print("\n--- Labels (First 5 rows) ---")
try:
    df_labels = pd.read_csv(label_file, nrows=5)
    print(df_labels)
    print("Columns:", df_labels.columns.tolist())
except Exception as e:
    print(f"Error reading labels: {e}")

# Check features (Feather usually requires reading the whole file, but let's see)
print("\n--- Features (First 5 rows) ---")
try:
    # Feather format is binary, typically we load it all. 
    # If it's huge, this might be slow, but usually feather is fast.
    df_features = pd.read_feather(feature_file)
    print(df_features.head(5))
    print("Shape:", df_features.shape)
    print("Columns (first 10):", df_features.columns.tolist()[:10])
except Exception as e:
    print(f"Error reading features: {e}")
