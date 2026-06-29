# ============================================================
# STEP 1: Install Libraries & Load the Dataset
# ============================================================
# pip install pandas numpy matplotlib seaborn scikit-learn
# pip install scikit-fuzzy tensorflow keras
#
# Dataset: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
# Download diabetes_prediction_dataset.csv and place in this folder.

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Load dataset ─────────────────────────────────────────────
df = pd.read_csv('diabetes_prediction_dataset.csv')

print("=" * 55)
print("  DIABETES PREDICTION DATASET - OVERVIEW")
print("=" * 55)

print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\nColumns: {list(df.columns)}")

print("\n── First 5 rows ─────────────────────────────────────────")
print(df.head())

print("\n── Data Types ───────────────────────────────────────────")
print(df.dtypes)

print("\n── Missing Values ───────────────────────────────────────")
print(df.isnull().sum())

print("\n── Class Distribution (Target: diabetes) ────────────────")
counts = df['diabetes'].value_counts()
print(f"  Non-diabetic (0): {counts[0]:,}  ({counts[0]/len(df)*100:.1f}%)")
print(f"  Diabetic    (1): {counts[1]:,}  ({counts[1]/len(df)*100:.1f}%)")

print("\n── Basic Statistics ─────────────────────────────────────")
print(df.describe())
