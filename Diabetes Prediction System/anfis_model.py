# import numpy as np
# import pickle
# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers

# # ── Custom ANFIS layer definitions ───────────────────────────
# class FuzzyMembershipLayer(layers.Layer):
#     def __init__(self, n_features, n_mf=3, **kwargs):
#         super().__init__(**kwargs)
#         self.n_features = n_features
#         self.n_mf = n_mf

#     def build(self, input_shape):
#         init_centers = np.tile(
#             np.linspace(0.15, 0.85, self.n_mf),
#             (self.n_features, 1)).astype(np.float32)
#         self.centers = self.add_weight(
#             name='centers', shape=(self.n_features, self.n_mf),
#             initializer=tf.constant_initializer(init_centers), trainable=True)
#         self.widths = self.add_weight(
#             name='widths', shape=(self.n_features, self.n_mf),
#             initializer=tf.constant_initializer(0.3),
#             constraint=keras.constraints.MinMaxNorm(min_value=0.05, max_value=1.0),
#             trainable=True)
#         super().build(input_shape)

#     def call(self, inputs):
#         x = tf.expand_dims(inputs, axis=-1)
#         c = tf.expand_dims(self.centers, axis=0)
#         s = tf.expand_dims(self.widths, axis=0)
#         return tf.exp(-0.5 * tf.square((x - c) / (s + 1e-6)))

#     def get_config(self):
#         config = super().get_config()
#         config.update({'n_features': self.n_features, 'n_mf': self.n_mf})
#         return config


# class FuzzyRuleLayer(layers.Layer):
#     def __init__(self, n_rules, n_features, n_mf=3, **kwargs):
#         super().__init__(**kwargs)
#         self.n_rules = n_rules
#         self.n_features = n_features
#         self.n_mf = n_mf

#     def build(self, input_shape):
#         self.antecedents = self.add_weight(
#             name='antecedents',
#             shape=(self.n_rules, self.n_features, self.n_mf),
#             initializer='random_normal', trainable=True)
#         super().build(input_shape)

#     def call(self, mu):
#         weights = tf.nn.softmax(self.antecedents, axis=-1)
#         mu_exp = tf.expand_dims(mu, axis=1)
#         w_exp  = tf.expand_dims(weights, axis=0)
#         w_mu   = tf.reduce_sum(mu_exp * w_exp, axis=-1)
#         rule_strength = tf.reduce_prod(w_mu, axis=-1)
#         return rule_strength / (
#             tf.reduce_sum(rule_strength, axis=-1, keepdims=True) + 1e-8)

#     def get_config(self):
#         config = super().get_config()
#         config.update({'n_rules': self.n_rules, 'n_features': self.n_features,
#                        'n_mf': self.n_mf})
#         return config


# class ConsequentLayer(layers.Layer):
#     def __init__(self, n_rules, n_features, **kwargs):
#         super().__init__(**kwargs)
#         self.n_rules = n_rules
#         self.n_features = n_features

#     def build(self, input_shape):
#         self.p = self.add_weight(name='p', shape=(self.n_rules, self.n_features),
#                                  initializer='glorot_uniform', trainable=True)
#         self.q = self.add_weight(name='q', shape=(self.n_rules,),
#                                  initializer='zeros', trainable=True)
#         super().build(input_shape)

#     def call(self, inputs):
#         norm_strength, x = inputs
#         x_exp  = tf.expand_dims(x, axis=1)
#         p_exp  = tf.expand_dims(self.p, axis=0)
#         linear = tf.reduce_sum(x_exp * p_exp, axis=-1) + self.q
#         return tf.reduce_sum(norm_strength * linear, axis=-1, keepdims=True)

#     def get_config(self):
#         config = super().get_config()
#         config.update({'n_rules': self.n_rules, 'n_features': self.n_features})
#         return config


# # ── Main ANFIS Model wrapper ──────────────────────────────────
# class ANFISModel:
#     def __init__(self):
#         custom_objects = {
#             'FuzzyMembershipLayer': FuzzyMembershipLayer,
#             'FuzzyRuleLayer':       FuzzyRuleLayer,
#             'ConsequentLayer':      ConsequentLayer,
#         }

#         # ✅ FIX 1: Load model once at startup
#         self.model = keras.models.load_model(
#             'anfis_diabetes.keras', custom_objects=custom_objects)

#         with open('data_bundle.pkl', 'rb') as f:
#             d = pickle.load(f)
#         self.scaler     = d['scaler']
#         self.le_gender  = d['le_gender']
#         self.le_smoking = d['le_smoking']

#         # ✅ FIX 2: Warm-up call — triggers TF JIT compilation NOW,
#         # during app startup (hidden from user), not on first prediction.
#         # Without this, the first predict() call takes 20-30 seconds.
#         dummy = np.zeros((1, 8), dtype=np.float32)
#         self.model.predict(dummy, verbose=0)

#     def predict(self, user_data):
#         """
#         Returns: (prediction, probability, risk_category, risk_factors, recommendations)
#         """
#         age             = user_data['age']
#         bmi             = user_data['bmi']
#         hba1c           = user_data['hba1c']
#         blood_glucose   = user_data['blood_glucose']
#         hypertension    = user_data['hypertension']
#         heart_disease   = user_data['heart_disease']
#         gender          = user_data['gender']
#         smoking_history = user_data['smoking_history']

#         # Encode gender
#         if gender not in self.le_gender.classes_:
#             gender = self.le_gender.classes_[0]
#         gender_enc = self.le_gender.transform([gender])[0]

#         # Map dropdown labels to dataset labels
#         smoking_map = {
#             'Never':       'never',
#             'Former':      'former',
#             'Current':     'current',
#             'No Info':     'No Info',
#             'Ever':        'ever',
#             'Not Current': 'not current',
#         }
#         smoking_key = smoking_map.get(smoking_history, 'never')
#         if smoking_key not in self.le_smoking.classes_:
#             smoking_key = 'never'
#         smoking_enc = self.le_smoking.transform([smoking_key])[0]

#         # Build and normalise feature vector
#         raw = np.array([[age, bmi, hba1c, blood_glucose,
#                          hypertension, heart_disease,
#                          gender_enc, smoking_enc]], dtype=np.float32)
#         raw_norm = self.scaler.transform(raw)

#         # ✅ FIX 3: Use tf.function compiled prediction for speed
#         prob = float(self.model(raw_norm, training=False).numpy()[0][0])
#         pred = int(prob >= 0.5)

#         # Risk category
#         if prob < 0.3:
#             risk_category = 'LOW RISK'
#         elif prob < 0.6:
#             risk_category = 'MODERATE RISK'
#         else:
#             risk_category = 'HIGH RISK'

#         # Fuzzy rule firing explanation
#         risk_factors = []
#         if hba1c >= 6.5:
#             risk_factors.append('High HbA1c (diabetic range) → strong positive signal')
#         elif hba1c >= 5.7:
#             risk_factors.append('Elevated HbA1c (pre-diabetic range) → moderate signal')
#         if blood_glucose >= 126:
#             risk_factors.append('High fasting glucose (diabetic range) → strong positive signal')
#         elif blood_glucose >= 100:
#             risk_factors.append('Impaired glucose → moderate positive signal')
#         if bmi >= 30:
#             risk_factors.append('Obese BMI → elevated risk contribution')
#         elif bmi >= 25:
#             risk_factors.append('Overweight BMI → moderate risk contribution')
#         if age >= 55:
#             risk_factors.append('Elderly age → elevated risk contribution')
#         if hypertension:
#             risk_factors.append('Hypertension present → additional risk factor')
#         if heart_disease:
#             risk_factors.append('Heart disease present → additional risk factor')
#         if not risk_factors:
#             risk_factors.append('No major individual risk factors identified')

#         # Recommendations
#         if len(risk_factors) == 1 and risk_factors[0].startswith('No major'):
#             recommendations = [
#                 'Maintain healthy weight and active lifestyle',
#                 'Annual blood glucose screening recommended',
#                 'Continue balanced diet and regular exercise',
#             ]
#         elif prob < 0.6:
#             recommendations = [
#                 'Consult physician — pre-diabetic indicators present',
#                 'Lifestyle intervention: diet and exercise',
#                 'Monitor HbA1c every 6 months',
#                 'Target BMI < 25 kg/m²',
#             ]
#         else:
#             recommendations = [
#                 '⚠️ Urgent medical evaluation recommended',
#                 'Full diabetes diagnostic workup (OGTT, repeat FPG)',
#                 'Immediate dietary counselling',
#                 'Blood pressure and lipid management',
#                 'Discuss pharmacological intervention if indicated',
#             ]

#         return pred, round(prob * 100, 1), risk_category, risk_factors, recommendations

import numpy as np
import pickle
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Custom ANFIS layer definitions ───────────────────────────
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


# ── Main ANFIS Model wrapper ──────────────────────────────────
class ANFISModel:
    def __init__(self):
        custom_objects = {
            'FuzzyMembershipLayer': FuzzyMembershipLayer,
            'FuzzyRuleLayer':       FuzzyRuleLayer,
            'ConsequentLayer':      ConsequentLayer,
        }

        # ✅ FIX 1: Load model once at startup
        self.model = keras.models.load_model(
            'anfis_diabetes.keras', custom_objects=custom_objects)

        with open('data_bundle.pkl', 'rb') as f:
            d = pickle.load(f)
        self.scaler     = d['scaler']
        self.le_gender  = d['le_gender']
        self.le_smoking = d['le_smoking']

        # ✅ FIX 2: Warm-up using model() directly — avoids Mac deadlock
        # that model.predict() causes inside cached functions on macOS.
        dummy = tf.constant(np.zeros((1, 8), dtype=np.float32))
        _ = self.model(dummy, training=False)

    def predict(self, user_data):
        """
        Returns: (prediction, probability, risk_category, risk_factors, recommendations)
        """
        age             = user_data['age']
        bmi             = user_data['bmi']
        hba1c           = user_data['hba1c']
        blood_glucose   = user_data['blood_glucose']
        hypertension    = user_data['hypertension']
        heart_disease   = user_data['heart_disease']
        gender          = user_data['gender']
        smoking_history = user_data['smoking_history']

        # Encode gender
        if gender not in self.le_gender.classes_:
            gender = self.le_gender.classes_[0]
        gender_enc = self.le_gender.transform([gender])[0]

        # Map dropdown labels to dataset labels
        smoking_map = {
            'Never':       'never',
            'Former':      'former',
            'Current':     'current',
            'No Info':     'No Info',
            'Ever':        'ever',
            'Not Current': 'not current',
        }
        smoking_key = smoking_map.get(smoking_history, 'never')
        if smoking_key not in self.le_smoking.classes_:
            smoking_key = 'never'
        smoking_enc = self.le_smoking.transform([smoking_key])[0]

        # Build and normalise feature vector
        raw = np.array([[age, bmi, hba1c, blood_glucose,
                         hypertension, heart_disease,
                         gender_enc, smoking_enc]], dtype=np.float32)
        raw_norm = self.scaler.transform(raw)

        # ✅ FIX 3: Use tf.function compiled prediction for speed
        prob = float(self.model(raw_norm, training=False).numpy()[0][0])
        pred = int(prob >= 0.5)

        # Risk category
        if prob < 0.3:
            risk_category = 'LOW RISK'
        elif prob < 0.6:
            risk_category = 'MODERATE RISK'
        else:
            risk_category = 'HIGH RISK'

        # Fuzzy rule firing explanation
        risk_factors = []
        if hba1c >= 6.5:
            risk_factors.append('High HbA1c (diabetic range) → strong positive signal')
        elif hba1c >= 5.7:
            risk_factors.append('Elevated HbA1c (pre-diabetic range) → moderate signal')
        if blood_glucose >= 126:
            risk_factors.append('High fasting glucose (diabetic range) → strong positive signal')
        elif blood_glucose >= 100:
            risk_factors.append('Impaired glucose → moderate positive signal')
        if bmi >= 30:
            risk_factors.append('Obese BMI → elevated risk contribution')
        elif bmi >= 25:
            risk_factors.append('Overweight BMI → moderate risk contribution')
        if age >= 55:
            risk_factors.append('Elderly age → elevated risk contribution')
        if hypertension:
            risk_factors.append('Hypertension present → additional risk factor')
        if heart_disease:
            risk_factors.append('Heart disease present → additional risk factor')
        if not risk_factors:
            risk_factors.append('No major individual risk factors identified')

        # Recommendations
        if len(risk_factors) == 1 and risk_factors[0].startswith('No major'):
            recommendations = [
                'Maintain healthy weight and active lifestyle',
                'Annual blood glucose screening recommended',
                'Continue balanced diet and regular exercise',
            ]
        elif prob < 0.6:
            recommendations = [
                'Consult physician — pre-diabetic indicators present',
                'Lifestyle intervention: diet and exercise',
                'Monitor HbA1c every 6 months',
                'Target BMI < 25 kg/m²',
            ]
        else:
            recommendations = [
                '⚠️ Urgent medical evaluation recommended',
                'Full diabetes diagnostic workup (OGTT, repeat FPG)',
                'Immediate dietary counselling',
                'Blood pressure and lipid management',
                'Discuss pharmacological intervention if indicated',
            ]

        return pred, round(prob * 100, 1), risk_category, risk_factors, recommendations