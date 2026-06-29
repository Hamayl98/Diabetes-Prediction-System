# ============================================================
# STEP 2: Exploratory Data Analysis (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
df = pd.read_csv('diabetes_prediction_dataset.csv')

# ── Colour palette ────────────────────────────────────────────
colors = {'non_diabetic': '#1D9E75', 'diabetic': '#D85A30', 'neutral': '#7F77DD'}

# ── Figure 1: Target distribution + feature histograms ───────
fig = plt.figure(figsize=(16, 12))
fig.suptitle('Diabetes Dataset — Exploratory Data Analysis', fontsize=16, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.5, wspace=0.4)

# Target pie
ax0 = fig.add_subplot(gs[0, :2])
vals = df['diabetes'].value_counts()
ax0.pie(vals, labels=['Non-diabetic', 'Diabetic'], autopct='%1.1f%%',
        colors=[colors['non_diabetic'], colors['diabetic']],
        startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
ax0.set_title('Class distribution', fontweight='bold')

# Age distribution by class
ax1 = fig.add_subplot(gs[0, 2:])
for label, grp in df.groupby('diabetes'):
    name = 'Diabetic' if label == 1 else 'Non-diabetic'
    col  = colors['diabetic'] if label == 1 else colors['non_diabetic']
    ax1.hist(grp['age'], bins=30, alpha=0.65, color=col, label=name, edgecolor='white')
ax1.set_title('Age distribution by class', fontweight='bold')
ax1.set_xlabel('Age'); ax1.set_ylabel('Count'); ax1.legend()

# Numeric feature histograms vs target
num_features = ['bmi', 'HbA1c_level', 'blood_glucose_level', 'age']
positions = [(1, 0), (1, 1), (1, 2), (1, 3)]
for feat, pos in zip(num_features, positions):
    ax = fig.add_subplot(gs[pos[0], pos[1]])
    for label, grp in df.groupby('diabetes'):
        col = colors['diabetic'] if label == 1 else colors['non_diabetic']
        ax.hist(grp[feat], bins=30, alpha=0.65, color=col, edgecolor='white', density=True)
    ax.set_title(feat.replace('_', ' ').title(), fontweight='bold')
    ax.set_xlabel(feat); ax.set_ylabel('Density')

# Categorical features — Gender
ax_gen = fig.add_subplot(gs[2, 0])
gen_pct = df.groupby('gender')['diabetes'].mean() * 100
ax_gen.bar(gen_pct.index, gen_pct.values, color=[colors['neutral'], colors['diabetic'], colors['non_diabetic']])
ax_gen.set_title('Diabetes % by gender', fontweight='bold')
ax_gen.set_ylabel('% diabetic')

# Smoking history
ax_smk = fig.add_subplot(gs[2, 1:3])
smk_pct = df.groupby('smoking_history')['diabetes'].mean() * 100
smk_pct.sort_values().plot(kind='barh', ax=ax_smk, color=colors['neutral'])
ax_smk.set_title('Diabetes % by smoking history', fontweight='bold')
ax_smk.set_xlabel('% diabetic')

# Correlation heatmap (numeric only)
ax_cor = fig.add_subplot(gs[2, 3])
num_df = df.select_dtypes(include=np.number)
corr = num_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax_cor, cmap='RdYlGn', center=0,
            annot=True, fmt='.2f', annot_kws={'size': 6},
            linewidths=0.4, cbar=False)
ax_cor.set_title('Correlation', fontweight='bold')
ax_cor.tick_params(axis='both', labelsize=6)

plt.savefig('eda_output.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA saved → eda_output.png")

# ── Key statistical insights ──────────────────────────────────
print("\n── Mean values: Diabetic vs Non-diabetic ────────────────")
print(df.groupby('diabetes')[['age','bmi','HbA1c_level','blood_glucose_level']].mean().round(2))

print("\n── Comorbidity rates in diabetic patients ────────────────")
diabetic = df[df['diabetes'] == 1]
print(f"  Hypertension: {diabetic['hypertension'].mean()*100:.1f}%")
print(f"  Heart disease: {diabetic['heart_disease'].mean()*100:.1f}%")
