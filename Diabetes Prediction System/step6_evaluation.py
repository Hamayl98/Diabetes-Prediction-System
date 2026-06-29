# ============================================================
# STEP 6: Model Evaluation
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    average_precision_score, f1_score
)
import tensorflow as tf
import keras
from keras import layers
import pickle
import warnings; warnings.filterwarnings('ignore')

# ── Custom layer definitions ──────────────────────────────────
class FuzzyMembershipLayer(layers.Layer):
    def __init__(self, n_features, n_mf=3, **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.n_mf = n_mf

    def build(self, input_shape):
        init_centers = np.tile(
            np.linspace(0.15, 0.85, self.n_mf),
            (self.n_features, 1)).astype(np.float32)
        self.centers = self.add_weight(
            name='centers', shape=(self.n_features, self.n_mf),
            initializer=tf.constant_initializer(init_centers), trainable=True)
        self.widths = self.add_weight(
            name='widths', shape=(self.n_features, self.n_mf),
            initializer=tf.constant_initializer(0.3),
            constraint=keras.constraints.MinMaxNorm(min_value=0.05, max_value=1.0),
            trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        x = tf.expand_dims(inputs, axis=-1)
        c = tf.expand_dims(self.centers, axis=0)
        s = tf.expand_dims(self.widths, axis=0)
        return tf.exp(-0.5 * tf.square((x - c) / (s + 1e-6)))

    def get_config(self):
        config = super().get_config()
        config.update({'n_features': self.n_features, 'n_mf': self.n_mf})
        return config


class FuzzyRuleLayer(layers.Layer):
    def __init__(self, n_rules, n_features, n_mf=3, **kwargs):
        super().__init__(**kwargs)
        self.n_rules = n_rules
        self.n_features = n_features
        self.n_mf = n_mf

    def build(self, input_shape):
        self.antecedents = self.add_weight(
            name='antecedents',
            shape=(self.n_rules, self.n_features, self.n_mf),
            initializer='random_normal', trainable=True)
        super().build(input_shape)

    def call(self, mu):
        weights = tf.nn.softmax(self.antecedents, axis=-1)
        mu_exp = tf.expand_dims(mu, axis=1)
        w_exp  = tf.expand_dims(weights, axis=0)
        w_mu   = tf.reduce_sum(mu_exp * w_exp, axis=-1)
        rule_strength = tf.reduce_prod(w_mu, axis=-1)
        return rule_strength / (
            tf.reduce_sum(rule_strength, axis=-1, keepdims=True) + 1e-8)

    def get_config(self):
        config = super().get_config()
        config.update({'n_rules': self.n_rules, 'n_features': self.n_features,
                       'n_mf': self.n_mf})
        return config


class ConsequentLayer(layers.Layer):
    def __init__(self, n_rules, n_features, **kwargs):
        super().__init__(**kwargs)
        self.n_rules = n_rules
        self.n_features = n_features

    def build(self, input_shape):
        self.p = self.add_weight(name='p', shape=(self.n_rules, self.n_features),
                                 initializer='glorot_uniform', trainable=True)
        self.q = self.add_weight(name='q', shape=(self.n_rules,),
                                 initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        norm_strength, x = inputs
        x_exp  = tf.expand_dims(x, axis=1)
        p_exp  = tf.expand_dims(self.p, axis=0)
        linear = tf.reduce_sum(x_exp * p_exp, axis=-1) + self.q
        return tf.reduce_sum(norm_strength * linear, axis=-1, keepdims=True)

    def get_config(self):
        config = super().get_config()
        config.update({'n_rules': self.n_rules, 'n_features': self.n_features})
        return config


# ── Load model using custom_objects ───────────────────────────
custom_objects = {
    'FuzzyMembershipLayer': FuzzyMembershipLayer,
    'FuzzyRuleLayer':       FuzzyRuleLayer,
    'ConsequentLayer':      ConsequentLayer,
}
model = keras.models.load_model('anfis_diabetes.keras', custom_objects=custom_objects)
print("Model loaded successfully ✓")

# ── Load test data ────────────────────────────────────────────
with open('data_bundle.pkl', 'rb') as f:
    d = pickle.load(f)
X_test, y_test = d['X_test'], d['y_test']

# ── Predictions ───────────────────────────────────────────────
y_prob = model.predict(X_test, verbose=0).flatten()
y_pred = (y_prob >= 0.5).astype(int)

# ── Classification report ─────────────────────────────────────
print("=" * 55)
print("  ANFIS DIABETES MODEL — TEST SET EVALUATION")
print("=" * 55)
print(classification_report(y_test, y_pred,
      target_names=['Non-diabetic', 'Diabetic'], digits=4))

# ── ROC & PR curves ───────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc     = auc(fpr, tpr)
prec, rec, _= precision_recall_curve(y_test, y_prob)
avg_prec    = average_precision_score(y_test, y_prob)

# ── Figure: 4-panel evaluation dashboard ─────────────────────
fig = plt.figure(figsize=(16, 10))
fig.suptitle('ANFIS Diabetes Prediction — Evaluation Dashboard',
             fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

colors = {'tp': '#1D9E75', 'fp': '#D85A30', 'neutral': '#7F77DD'}

# 1. Confusion matrix
ax_cm = fig.add_subplot(gs[0, 0])
cm = confusion_matrix(y_test, y_pred)
ax_cm.imshow(cm, cmap='YlOrRd')
ax_cm.set_xticks([0, 1]); ax_cm.set_yticks([0, 1])
ax_cm.set_xticklabels(['Pred 0', 'Pred 1'])
ax_cm.set_yticklabels(['True 0', 'True 1'])
for i in range(2):
    for j in range(2):
        ax_cm.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                   fontsize=14, fontweight='bold',
                   color='white' if cm[i, j] > cm.max() * 0.6 else 'black')
ax_cm.set_title('Confusion Matrix', fontweight='bold')

# 2. ROC curve
ax_roc = fig.add_subplot(gs[0, 1])
ax_roc.plot(fpr, tpr, color=colors['tp'], lw=2.5, label=f'ROC AUC = {roc_auc:.4f}')
ax_roc.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
ax_roc.fill_between(fpr, tpr, alpha=0.08, color=colors['tp'])
ax_roc.set_xlabel('False Positive Rate'); ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('ROC Curve', fontweight='bold'); ax_roc.legend()
ax_roc.grid(alpha=0.3); ax_roc.spines[['top', 'right']].set_visible(False)

# 3. Precision-Recall curve
ax_pr = fig.add_subplot(gs[0, 2])
ax_pr.plot(rec, prec, color=colors['neutral'], lw=2.5, label=f'AP = {avg_prec:.4f}')
ax_pr.fill_between(rec, prec, alpha=0.08, color=colors['neutral'])
ax_pr.set_xlabel('Recall'); ax_pr.set_ylabel('Precision')
ax_pr.set_title('Precision-Recall Curve', fontweight='bold'); ax_pr.legend()
ax_pr.grid(alpha=0.3); ax_pr.spines[['top', 'right']].set_visible(False)

# 4. Probability distribution
ax_dist = fig.add_subplot(gs[1, :2])
ax_dist.hist(y_prob[y_test == 0], bins=60, color=colors['tp'],
             alpha=0.65, density=True, label='Non-diabetic')
ax_dist.hist(y_prob[y_test == 1], bins=60, color=colors['fp'],
             alpha=0.65, density=True, label='Diabetic')
ax_dist.axvline(0.5, color='black', linestyle='--', linewidth=1.5, label='Threshold 0.5')
ax_dist.set_xlabel('Predicted probability of diabetes')
ax_dist.set_ylabel('Density')
ax_dist.set_title('Prediction Score Distribution', fontweight='bold')
ax_dist.legend(); ax_dist.grid(alpha=0.3)
ax_dist.spines[['top', 'right']].set_visible(False)

# 5. Summary metrics bar chart
ax_bar = fig.add_subplot(gs[1, 2])
f1       = f1_score(y_test, y_pred)
prec_val = cm[1, 1] / (cm[1, 1] + cm[0, 1] + 1e-9)
rec_val  = cm[1, 1] / (cm[1, 1] + cm[1, 0] + 1e-9)
acc_val  = (cm[0, 0] + cm[1, 1]) / cm.sum()

metrics    = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
values     = [acc_val, prec_val, rec_val, f1, roc_auc]
bar_colors = [colors['tp'], colors['neutral'], colors['fp'],
              colors['neutral'], colors['tp']]

bars = ax_bar.barh(metrics, values, color=bar_colors, alpha=0.85, height=0.55)
for bar, val in zip(bars, values):
    ax_bar.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=10)
ax_bar.set_xlim(0, 1.12)
ax_bar.set_title('Performance Metrics', fontweight='bold')
ax_bar.grid(axis='x', alpha=0.3)
ax_bar.spines[['top', 'right']].set_visible(False)

plt.savefig('evaluation_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("Evaluation dashboard saved → evaluation_dashboard.png")

# ── Threshold sensitivity analysis ───────────────────────────
print("\n── Threshold Analysis ───────────────────────────────────")
print(f"{'Threshold':>12}  {'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}")
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    yp  = (y_prob >= thresh).astype(int)
    cm2 = confusion_matrix(y_test, yp)
    acc = (cm2[0,0]+cm2[1,1]) / cm2.sum()
    pre = cm2[1,1] / (cm2[1,1]+cm2[0,1]+1e-9)
    rec = cm2[1,1] / (cm2[1,1]+cm2[1,0]+1e-9)
    f1_ = 2*pre*rec/(pre+rec+1e-9)
    print(f"  {thresh:>10.1f}  {acc:>10.4f}  {pre:>10.4f}  {rec:>10.4f}  {f1_:>10.4f}")

print("\nStep 6 complete ✓")