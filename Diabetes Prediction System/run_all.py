#!/usr/bin/env python3
# ============================================================
# RUN_ALL.py  — Execute all steps of the Neuro-Fuzzy
#               Diabetes Prediction System in order
# ============================================================
#
# SETUP:
#   1. Download diabetes_prediction_dataset.csv from Kaggle
#      (https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
#      and place it in this folder.
#
#   2. Install dependencies:
#      pip install pandas numpy matplotlib seaborn scikit-learn
#      pip install scikit-fuzzy tensorflow imbalanced-learn
#
#   3. Run:
#      python run_all.py
# ============================================================

import subprocess, sys

steps = [
    ('step1_load_data (1).py',    'Step 1 — Load & inspect dataset'),
    ('step2_eda.py',          'Step 2 — Exploratory Data Analysis'),
    ('step3_preprocessing (1).py','Step 3 — Preprocessing & SMOTE balancing'),
    ('step4_fuzzy_mf.py',     'Step 4 — Fuzzy membership functions'),
    ('step5_anfis_model.py',  'Step 5 — Build & train ANFIS model'),
    ('step6_evaluation.py',   'Step 6 — Evaluate on test set'),
    ('step7_predict.py',      'Step 7 — Predict example patients'),
]

def run_step(script, description):
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"  ✗  {script} failed — check errors above")
        sys.exit(1)
    print(f"  ✓  {description} complete")

for script, desc in steps:
    run_step(script, desc)

print(f"\n{'★'*60}")
print("  ALL STEPS COMPLETE!")
print(f"{'★'*60}")
print("""
Generated files:
  eda_output.png            — EDA charts
  fuzzy_mf.png              — Membership function plots
  training_curves.png       — Loss/accuracy/AUC curves
  evaluation_dashboard.png  — Full evaluation dashboard
  data_bundle.pkl           — Preprocessed data
  anfis_diabetes.keras      — Trained ANFIS model
  best_anfis.keras          — Best checkpoint
""")
