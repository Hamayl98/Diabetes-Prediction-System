# ============================================================
# STEP 5: ANFIS — Adaptive Neuro-Fuzzy Inference System
# ============================================================
#
# ANFIS Architecture (5 layers):
#
#  Input      Layer 1      Layer 2      Layer 3    Layer 4      Layer 5
#  Features → Fuzzification → Rule     → Norm    → Consequent → Output
#             (membership)   Strength   Firing     (linear)     (sigmoid)
#
# We implement this as a custom Keras model.
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import pickle
import warnings; warnings.filterwarnings('ignore')

# ── Load preprocessed data ────────────────────────────────────
with open('data_bundle.pkl', 'rb') as f:
    d = pickle.load(f)

X_train, y_train = d['X_train'], d['y_train']
X_val,   y_val   = d['X_val'],   d['y_val']
X_test,  y_test  = d['X_test'],  d['y_test']

print(f"X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")

# ── Fuzzy Membership Layer ────────────────────────────────────
class FuzzyMembershipLayer(layers.Layer):
    """
    Layer 1 — Fuzzification
    Learnable Gaussian membership functions: μ(x) = exp(-0.5 * ((x - c) / σ)²)
    Each feature gets n_mf membership functions.
    """
    def __init__(self, n_features, n_mf=3, **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.n_mf       = n_mf

    def build(self, input_shape):
        # Centers initialised evenly across [0, 1]
        init_centers = np.tile(
            np.linspace(0.15, 0.85, self.n_mf),
            (self.n_features, 1)
        ).astype(np.float32)

        self.centers = self.add_weight(
            name='centers', shape=(self.n_features, self.n_mf),
            initializer=tf.constant_initializer(init_centers),
            trainable=True)

        self.widths = self.add_weight(
            name='widths', shape=(self.n_features, self.n_mf),
            initializer=tf.constant_initializer(0.3),
            constraint=keras.constraints.MinMaxNorm(min_value=0.05, max_value=1.0),
            trainable=True)

        super().build(input_shape)

    def call(self, inputs):
        # inputs: (batch, n_features)
        # Expand to (batch, n_features, 1) for broadcasting
        x = tf.expand_dims(inputs, axis=-1)           # (B, F, 1)
        c = tf.expand_dims(self.centers, axis=0)      # (1, F, MF)
        s = tf.expand_dims(self.widths, axis=0)       # (1, F, MF)

        # Gaussian MF: shape (B, F, MF)
        mu = tf.exp(-0.5 * tf.square((x - c) / (s + 1e-6)))
        return mu   # (B, F, MF)


# ── Rule Strength Layer ───────────────────────────────────────
class FuzzyRuleLayer(layers.Layer):
    """
    Layers 2 & 3 — Rule firing strength & normalisation
    For each rule, compute product of selected membership degrees,
    then normalise across all rules (w_i / sum(w_j)).
    """
    def __init__(self, n_rules, n_features, n_mf=3, **kwargs):
        super().__init__(**kwargs)
        self.n_rules    = n_rules
        self.n_features = n_features
        self.n_mf       = n_mf

    def build(self, input_shape):
        # Rule antecedent selector: which MF for each feature, per rule
        # Initialise to uniform soft selection (learnable via softmax)
        self.antecedents = self.add_weight(
            name='antecedents',
            shape=(self.n_rules, self.n_features, self.n_mf),
            initializer='random_normal',
            trainable=True)
        super().build(input_shape)

    def call(self, mu):
        # mu: (B, F, MF)
        # antecedent weights: soft selection via softmax over MFs
        weights = tf.nn.softmax(self.antecedents, axis=-1)  # (R, F, MF)

        # Weighted membership for each rule:
        # mu_weighted[b, r, f] = sum over MF: mu[b, f, mf] * weights[r, f, mf]
        mu_exp  = tf.expand_dims(mu, axis=1)         # (B, 1, F, MF)
        w_exp   = tf.expand_dims(weights, axis=0)    # (1, R, F, MF)
        w_mu    = tf.reduce_sum(mu_exp * w_exp, axis=-1)  # (B, R, F)

        # Rule strength = product across features
        rule_strength = tf.reduce_prod(w_mu, axis=-1)  # (B, R)

        # Normalise: w̄_r = w_r / (sum_j w_j + ε)
        norm_strength = rule_strength / (
            tf.reduce_sum(rule_strength, axis=-1, keepdims=True) + 1e-8)

        return norm_strength   # (B, R)


# ── Consequent Layer (linear) ─────────────────────────────────
class ConsequentLayer(layers.Layer):
    """
    Layer 4 — Consequent parameters
    Output = sum_r( w̄_r * (p_r · x + q_r) )
    i.e. each rule has a linear consequent in input space.
    """
    def __init__(self, n_rules, n_features, **kwargs):
        super().__init__(**kwargs)
        self.n_rules    = n_rules
        self.n_features = n_features

    def build(self, input_shape):
        self.p = self.add_weight(name = 'p', shape=(self.n_rules, self.n_features),
                                 initializer='glorot_uniform', trainable=True)
        self.q = self.add_weight(name = 'q', shape=(self.n_rules,),
                                 initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        norm_strength, x = inputs   # (B, R),  (B, F)

        # Consequent for each rule: (B, R)
        x_exp  = tf.expand_dims(x, axis=1)       # (B, 1, F)
        p_exp  = tf.expand_dims(self.p, axis=0)  # (1, R, F)
        linear = tf.reduce_sum(x_exp * p_exp, axis=-1) + self.q  # (B, R)

        # Weighted sum: (B,)
        output = tf.reduce_sum(norm_strength * linear, axis=-1, keepdims=True)
        return output


# ── Full ANFIS Model ──────────────────────────────────────────
def build_anfis(n_features=8, n_mf=3, n_rules=27):
    """
    n_rules: typically n_mf^(key_features) — here we use a hybrid approach
    where rules are learned, not enumerated (scalable for 8 features).
    """
    inp = keras.Input(shape=(n_features,), name='features')

    # Layer 1: Fuzzification
    mu = FuzzyMembershipLayer(n_features, n_mf, name='fuzzify')(inp)

    # Layers 2 & 3: Rule strength + normalisation
    norm_w = FuzzyRuleLayer(n_rules, n_features, n_mf, name='rules')(mu)

    # Layer 4: Consequent
    out_raw = ConsequentLayer(n_rules, n_features, name='consequent')([norm_w, inp])

    # Layer 5: Sigmoid output (binary classification)
    out = layers.Activation('sigmoid', name='output')(out_raw)

    model = Model(inputs=inp, outputs=out, name='ANFIS_Diabetes')
    return model


# ── Build & compile ───────────────────────────────────────────
N_MF    = 3
N_RULES = 27   # 3^3 representative rules (learned, not enumerated)
N_FEAT  = X_train.shape[1]

model = build_anfis(n_features=N_FEAT, n_mf=N_MF, n_rules=N_RULES)
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy',
             keras.metrics.AUC(name='auc'),
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

# ── Callbacks ─────────────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_auc', patience=15, restore_best_weights=True, mode='max'),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=7, min_lr=1e-5, verbose=1),
    keras.callbacks.ModelCheckpoint(
        'best_anfis.keras', monitor='val_auc', save_best_only=True, mode='max')
]

# ── Train ─────────────────────────────────────────────────────
print("\n── Training ANFIS model ─────────────────────────────────")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=512,
    callbacks=callbacks,
    verbose=1
)

# ── Training curves ───────────────────────────────────────────
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('ANFIS Training Curves', fontsize=13, fontweight='bold')

for ax, metric, title in zip(axes,
        ['loss', 'accuracy', 'auc'],
        ['Binary Cross-Entropy', 'Accuracy', 'AUC-ROC']):
    ax.plot(history.history[metric], color='#1D9E75', label='Train')
    ax.plot(history.history[f'val_{metric}'], color='#D85A30', label='Validation')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Epoch'); ax.set_ylabel(title)
    ax.legend(); ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("Training curves saved → training_curves.png")

# ── Save model ────────────────────────────────────────────────
model.save('anfis_diabetes.keras')
print("\nModel saved → anfis_diabetes.keras")
