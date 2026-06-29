# ============================================================
# STEP 3: Preprocessing & Feature Engineering
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE          # pip install imbalanced-learn
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('diabetes_prediction_dataset.csv')

print("=" * 55)
print("  PREPROCESSING PIPELINE")
print("=" * 55)

# ── 1. Encode categorical variables ──────────────────────────
le_gender  = LabelEncoder()
le_smoking = LabelEncoder()

df['gender_enc']        = le_gender.fit_transform(df['gender'])
df['smoking_history_enc'] = le_smoking.fit_transform(df['smoking_history'])

print(f"\nGender mapping:         {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}")
print(f"Smoking mapping:        {dict(zip(le_smoking.classes_, le_smoking.transform(le_smoking.classes_)))}")

# ── 2. Select final feature set ───────────────────────────────
FEATURES = [
    'age',
    'bmi',
    'HbA1c_level',
    'blood_glucose_level',
    'hypertension',
    'heart_disease',
    'gender_enc',
    'smoking_history_enc'
]
TARGET = 'diabetes'

X = df[FEATURES].values
y = df[TARGET].values

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target shape:         {y.shape}")

# ── 3. Handle class imbalance with SMOTE ─────────────────────
print(f"\nBefore SMOTE — Class 0: {(y==0).sum():,}  Class 1: {(y==1).sum():,}")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)
print(f"After  SMOTE — Class 0: {(y_res==0).sum():,}  Class 1: {(y_res==1).sum():,}")

# ── 4. Normalise features to [0, 1] for fuzzy logic ──────────
scaler = MinMaxScaler(feature_range=(0, 1))
X_norm = scaler.fit_transform(X_res)

print(f"\nFeature ranges after normalisation:")
for i, feat in enumerate(FEATURES):
    print(f"  {feat:30s}  [{X_norm[:, i].min():.3f}, {X_norm[:, i].max():.3f}]")

# ── 5. Train / validation / test split ───────────────────────
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X_norm, y_res, test_size=0.15, random_state=42, stratify=y_res)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.176, random_state=42, stratify=y_trainval)
# 0.176 of 85% ≈ 15% of total → 70/15/15 split

print(f"\nSplit sizes:")
print(f"  Train:      {X_train.shape[0]:,} samples")
print(f"  Validation: {X_val.shape[0]:,} samples")
print(f"  Test:       {X_test.shape[0]:,} samples")

# ── 6. Save processed data ────────────────────────────────────
import pickle
data_bundle = {
    'X_train': X_train, 'y_train': y_train,
    'X_val':   X_val,   'y_val':   y_val,
    'X_test':  X_test,  'y_test':  y_test,
    'scaler':  scaler,
    'features': FEATURES,
    'le_gender': le_gender,
    'le_smoking': le_smoking
}
with open('data_bundle.pkl', 'wb') as f:
    pickle.dump(data_bundle, f)

print("\nProcessed data saved → data_bundle.pkl")
print("Done ✓")
