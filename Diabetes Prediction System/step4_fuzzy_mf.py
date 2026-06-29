# ============================================================
# STEP 4: Fuzzy Membership Functions
# ============================================================
# This is the "Fuzzy" part of the Neuro-Fuzzy system.
# We fuzzify continuous features (age, bmi, HbA1c, glucose)
# into linguistic terms: Low / Medium / High.
# These become inputs to the ANFIS neural network.

import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz           # pip install scikit-fuzzy
from skfuzzy import control as ctrl
import warnings; warnings.filterwarnings('ignore')

# ── Universe of discourse for each feature (0–1 normalised) ──
# After MinMaxScaler, all features lie in [0, 1]

def triangular_mf(x, a, b, c):
    """Triangular membership function."""
    return np.maximum(0, np.minimum((x - a) / (b - a + 1e-9),
                                    (c - x) / (c - b + 1e-9)))

def trapezoidal_mf(x, a, b, c, d):
    """Trapezoidal membership function."""
    return np.maximum(0, np.minimum(
        np.minimum((x - a) / (b - a + 1e-9), 1),
        (d - x) / (d - c + 1e-9)))

# ── Define membership functions for 4 key features ───────────
x = np.linspace(0, 1, 500)

MF_DEFINITIONS = {
    'Age (normalised)': {
        'Low (young)':   lambda x: trapezoidal_mf(x, 0.0, 0.0, 0.2, 0.4),
        'Medium (middle)': lambda x: triangular_mf(x, 0.25, 0.5, 0.75),
        'High (elderly)':  lambda x: trapezoidal_mf(x, 0.6, 0.8, 1.0, 1.0),
    },
    'BMI (normalised)': {
        'Low (underweight)': lambda x: trapezoidal_mf(x, 0.0, 0.0, 0.15, 0.35),
        'Medium (normal)':   lambda x: triangular_mf(x, 0.2, 0.4, 0.6),
        'High (obese)':      lambda x: trapezoidal_mf(x, 0.5, 0.7, 1.0, 1.0),
    },
    'HbA1c (normalised)': {
        'Low (normal)':    lambda x: trapezoidal_mf(x, 0.0, 0.0, 0.3, 0.5),
        'Medium (pre-DM)': lambda x: triangular_mf(x, 0.35, 0.55, 0.75),
        'High (diabetic)': lambda x: trapezoidal_mf(x, 0.65, 0.8, 1.0, 1.0),
    },
    'Blood Glucose (normalised)': {
        'Low (normal)':    lambda x: trapezoidal_mf(x, 0.0, 0.0, 0.25, 0.45),
        'Medium (risk)':   lambda x: triangular_mf(x, 0.3, 0.5, 0.7),
        'High (diabetic)': lambda x: trapezoidal_mf(x, 0.6, 0.75, 1.0, 1.0),
    },
}

colors = ['#1D9E75', '#7F77DD', '#D85A30']
labels = ['Low', 'Medium', 'High']

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle('Fuzzy Membership Functions — Diabetes Prediction System',
             fontsize=14, fontweight='bold')

for ax, (feat_name, mfs) in zip(axes.flat, MF_DEFINITIONS.items()):
    for (mf_label, mf_fn), color in zip(mfs.items(), colors):
        y = mf_fn(x)
        ax.plot(x, y, color=color, linewidth=2.5, label=mf_label)
        ax.fill_between(x, y, alpha=0.12, color=color)

    ax.set_title(feat_name, fontweight='bold')
    ax.set_xlabel('Normalised value [0, 1]')
    ax.set_ylabel('Membership degree μ')
    ax.set_ylim(-0.05, 1.15)
    ax.legend(fontsize=9, loc='upper center', ncol=3)
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('fuzzy_mf.png', dpi=150, bbox_inches='tight')
plt.show()
print("Fuzzy membership functions saved → fuzzy_mf.png")

# ── Fuzzification function ────────────────────────────────────
def fuzzify(x_norm, feature_idx):
    """
    Returns [low, medium, high] membership degrees
    for a normalised scalar x_norm, given feature index:
    0=age, 1=bmi, 2=HbA1c, 3=glucose
    """
    fns = list(MF_DEFINITIONS.values())[feature_idx]
    fn_list = list(fns.values())
    return np.array([fn(np.array([x_norm]))[0] for fn in fn_list])

# ── Example fuzzification ─────────────────────────────────────
print("\n── Example: fuzzify a patient ───────────────────────────")
example = {'age_norm': 0.65, 'bmi_norm': 0.70, 'hba1c_norm': 0.75, 'glucose_norm': 0.80}
feat_names = list(MF_DEFINITIONS.keys())

for i, (key, val) in enumerate(example.items()):
    memberships = fuzzify(val, i)
    print(f"\n  {feat_names[i]}: {val}")
    for lbl, mu in zip(labels, memberships):
        bar = '█' * int(mu * 20)
        print(f"    {lbl:10s}: {mu:.3f}  {bar}")

print("\nFuzzification complete ✓")

# ── Save MF definitions for use in ANFIS layer ───────────────
import pickle
with open('mf_definitions.pkl', 'wb') as f:
    pickle.dump({'mf_defs': MF_DEFINITIONS, 'fuzzify': fuzzify}, f)

print("MF definitions saved → mf_definitions.pkl")
