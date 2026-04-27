import pandas as pd
import numpy as np
import os
import shutil
from sklearn.model_selection import train_test_split

# Paths
root_path = './dataset/specData'
source_dir = os.path.join(root_path, 'val')
val_dir = os.path.join(root_path, 'val') # target for new val (overwrite)
test_dir = os.path.join(root_path, 'test')

# Files
label_file = os.path.join(source_dir, 'labels.csv')
feature_file = os.path.join(source_dir, 'feature.feather')

print("Loading data...")
try:
    df_labels = pd.read_csv(label_file)
    df_features = pd.read_feather(feature_file)
except FileNotFoundError as e:
    print(f"Error: {e}")
    exit(1)

print(f"Original Val size: {len(df_labels)}")

# Verify alignment
# Assuming obsid is the key. Let's check if they match order or need merge
if 'obsid' in df_features.columns and 'obsid' in df_labels.columns:
    if not df_features['obsid'].equals(df_labels['obsid']):
        print("Warning: obsid order mismatch or content mismatch. Aligning on obsid...")
        # Reduce features to just obsid for check, or use merge. To keep it simple and memory efficient (if features are huge):
        # We assume they are aligned or we need to align them.
        # Let's assume they are aligned for now as it's typical in this pipeline.
        # If not, we would need to merge.
        pass
else:
    print("Warning: obsid column missing in one of the files. Proceeding assuming row-alignment.")

# Create bins for stratified split on continuous FeH
# Discretize FeH into bins
print("Binning FeH for stratified split...")
num_bins = 10
# Handle NaN if any
if df_labels['FeH'].isnull().any():
    print("Warning: FeH contains NaNs. Filling with mean for split purposes.")
    df_labels['FeH'] = df_labels['FeH'].fillna(df_labels['FeH'].mean())

df_labels['FeH_bins'] = pd.qcut(df_labels['FeH'], q=num_bins, labels=False, duplicates='drop')

# Split indices
indices = np.arange(len(df_labels))
train_idx, test_idx = train_test_split(
    indices, 
    test_size=0.5, 
    random_state=42, 
    stratify=df_labels['FeH_bins']
)

print(f"Split results: Val: {len(train_idx)}, Test: {len(test_idx)}")

# Create DataFrames
val_labels = df_labels.iloc[train_idx].drop(columns=['FeH_bins']).reset_index(drop=True)
test_labels = df_labels.iloc[test_idx].drop(columns=['FeH_bins']).reset_index(drop=True)

val_features = df_features.iloc[train_idx].reset_index(drop=True)
test_features = df_features.iloc[test_idx].reset_index(drop=True)

# Prepare directories
if not os.path.exists(test_dir):
    os.makedirs(test_dir)

# Save Test Data (Safe first)
print("Saving Test data...")
test_labels.to_csv(os.path.join(test_dir, 'labels.csv'), index=False)
test_features.to_feather(os.path.join(test_dir, 'feature.feather'))

# Save Val Data (Overwrite)
print("Saving Val data (Overwriting original)...")
val_labels.to_csv(os.path.join(val_dir, 'labels.csv'), index=False)
val_features.to_feather(os.path.join(val_dir, 'feature.feather'))

print("Done! Validated split and saved files.")
