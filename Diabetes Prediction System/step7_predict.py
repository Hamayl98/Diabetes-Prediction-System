# ============================================================
# STEP 7: Predict New Patients — Diabetes Risk System
# ============================================================
# Run this after training. It loads the saved model & scaler,
# accepts patient data, and outputs:
#   • Risk probability
#   • Risk category (Low / Moderate / High)
#   • Fuzzy rule explanation
#   • Clinical recommendations


import numpy as np
import pickle
import tensorflow as tf
import keras
from keras import layers
import warnings; warnings.filterwarnings('ignore')

# ── Custom layer definitions (required to load ANFIS model) ──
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


# ── Load model and data ───────────────────────────────────────
custom_objects = {
    'FuzzyMembershipLayer': FuzzyMembershipLayer,
    'FuzzyRuleLayer':       FuzzyRuleLayer,
    'ConsequentLayer':      ConsequentLayer,
}
model = keras.models.load_model('anfis_diabetes.keras', custom_objects=custom_objects)
print("Model loaded successfully ✓")

with open('data_bundle.pkl', 'rb') as f:
    d = pickle.load(f)
scaler     = d['scaler']
le_gender  = d['le_gender']
le_smoking = d['le_smoking']
features   = d['features']

# ── Helper: categorise features ───────────────────────────────
def categorise_age(age):
    if age < 35:   return 'Young'
    elif age < 55: return 'Middle-aged'
    else:          return 'Elderly'

def categorise_bmi(bmi):
    if bmi < 18.5: return 'Underweight'
    elif bmi < 25: return 'Normal'
    elif bmi < 30: return 'Overweight'
    else:          return 'Obese'

def categorise_hba1c(hba1c):
    if hba1c < 5.7:  return 'Normal'
    elif hba1c < 6.5: return 'Pre-diabetic'
    else:             return 'Diabetic range'

def categorise_glucose(glucose):
    if glucose < 100:  return 'Normal'
    elif glucose < 126: return 'Impaired (pre-DM)'
    else:               return 'Diabetic range'

# ── Main prediction function ──────────────────────────────────
def predict_diabetes(
    age, bmi, HbA1c_level, blood_glucose_level,
    hypertension=0, heart_disease=0,
    gender='Male', smoking_history='never',
    threshold=0.5
):
    # Encode categoricals
    if gender not in le_gender.classes_:
        gender = le_gender.classes_[0]
    if smoking_history not in le_smoking.classes_:
        smoking_history = 'never'

    gender_enc  = le_gender.transform([gender])[0]
    smoking_enc = le_smoking.transform([smoking_history])[0]

    # Build raw feature vector
    raw = np.array([[
        age, bmi, HbA1c_level, blood_glucose_level,
        hypertension, heart_disease,
        gender_enc, smoking_enc
    ]], dtype=np.float32)

    # Normalise
    raw_norm = scaler.transform(raw)

    # Predict
    prob = float(model.predict(raw_norm, verbose=0)[0][0])
    pred = int(prob >= threshold)

    # Risk category
    if prob < 0.3:
        risk_cat = 'LOW RISK';      risk_sym = '🟢'
    elif prob < 0.6:
        risk_cat = 'MODERATE RISK'; risk_sym = '🟡'
    else:
        risk_cat = 'HIGH RISK';     risk_sym = '🔴'

    print("\n" + "=" * 58)
    print("  ANFIS DIABETES RISK PREDICTION REPORT")
    print("=" * 58)

    print("\n── Patient Profile ──────────────────────────────────────")
    print(f"  Age:                  {age} yrs  ({categorise_age(age)})")
    print(f"  Gender:               {gender}")
    print(f"  BMI:                  {bmi:.1f}  ({categorise_bmi(bmi)})")
    print(f"  HbA1c:                {HbA1c_level:.1f}%  ({categorise_hba1c(HbA1c_level)})")
    print(f"  Blood Glucose:        {blood_glucose_level:.0f} mg/dL  ({categorise_glucose(blood_glucose_level)})")
    print(f"  Hypertension:         {'Yes' if hypertension else 'No'}")
    print(f"  Heart Disease:        {'Yes' if heart_disease else 'No'}")
    print(f"  Smoking History:      {smoking_history}")

    print("\n── ANFIS Neuro-Fuzzy Prediction ──────────────────────────")
    print(f"  Risk Probability:     {prob*100:.1f}%")
    print(f"  Risk Category:        {risk_sym}  {risk_cat}")
    print(f"  Classification:       {'DIABETIC' if pred else 'NON-DIABETIC'}")

    print("\n── Fuzzy Rule Firing (interpretation) ───────────────────")
    risk_factors = []
    if HbA1c_level >= 6.5:        risk_factors.append("High HbA1c (diabetic range) → strong positive signal")
    elif HbA1c_level >= 5.7:      risk_factors.append("Elevated HbA1c (pre-diabetic range) → moderate signal")
    if blood_glucose_level >= 126: risk_factors.append("High fasting glucose (diabetic range) → strong positive signal")
    elif blood_glucose_level >= 100: risk_factors.append("Impaired glucose → moderate positive signal")
    if bmi >= 30:                  risk_factors.append("Obese BMI → elevated risk contribution")
    elif bmi >= 25:                risk_factors.append("Overweight BMI → moderate risk contribution")
    if age >= 55:                  risk_factors.append("Elderly age → elevated risk contribution")
    if hypertension:               risk_factors.append("Hypertension present → additional risk factor")
    if heart_disease:              risk_factors.append("Heart disease present → additional risk factor")
    if not risk_factors:           risk_factors.append("No major individual risk factors identified")

    for rf in risk_factors:
        print(f"  ✦  {rf}")

    print("\n── Clinical Recommendations ─────────────────────────────")
    if len(risk_factors) == 1 and risk_factors[0].startswith("No major"):
        recs = [
            "Maintain healthy weight and active lifestyle",
            "Annual blood glucose screening recommended",
            "Continue balanced diet and regular exercise"
        ]
    elif prob < 0.6:
        recs = [
            "Consult physician — pre-diabetic indicators present",
            "Lifestyle intervention: diet and exercise",
            "Monitor HbA1c every 6 months",
            "Target BMI < 25 kg/m²"
        ]
    else:
        recs = [
            "⚠  Urgent medical evaluation recommended",
            "Full diabetes diagnostic workup (OGTT, repeat FPG)",
            "Immediate dietary counselling",
            "Blood pressure and lipid management",
            "Discuss pharmacological intervention if indicated"
        ]

    for rec in recs:
        print(f"  →  {rec}")

    print("\n" + "─" * 58)
    print("  NOTE: This is an AI prediction tool only.")
    print("  Always confirm with a qualified healthcare professional.")
    print("─" * 58 + "\n")

    return {'probability': prob, 'risk_category': risk_cat,
            'prediction': pred, 'risk_factors': risk_factors}


# ── Example patients ──────────────────────────────────────────
if __name__ == '__main__':

    print("\n" + "★" * 58)
    print("  EXAMPLE 1: High-risk patient")
    print("★" * 58)
    predict_diabetes(
        age=62, bmi=35.2, HbA1c_level=7.8, blood_glucose_level=185,
        hypertension=1, heart_disease=0,
        gender='Male', smoking_history='former'
    )

    print("\n" + "★" * 58)
    print("  EXAMPLE 2: Low-risk patient")
    print("★" * 58)
    predict_diabetes(
        age=28, bmi=22.5, HbA1c_level=5.1, blood_glucose_level=88,
        hypertension=0, heart_disease=0,
        gender='Female', smoking_history='never'
    )

    print("\n" + "★" * 58)
    print("  EXAMPLE 3: Moderate-risk patient (pre-diabetic)")
    print("★" * 58)
    predict_diabetes(
        age=48, bmi=28.7, HbA1c_level=6.1, blood_glucose_level=118,
        hypertension=1, heart_disease=0,
        gender='Female', smoking_history='never',
        threshold=0.5
    )