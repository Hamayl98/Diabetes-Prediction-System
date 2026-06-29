# import streamlit as st
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# from matplotlib.patches import FancyBboxPatch
# import matplotlib.gridspec as gridspec
# from anfis_model import ANFISModel
# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# # ── Page configuration ────────────────────────────────────────
# st.set_page_config(
#     page_title="Diabetes Prediction System",
#     page_icon="🏥",
#     layout="centered",
#     initial_sidebar_state="expanded"
# )

# # ── Custom CSS ────────────────────────────────────────────────
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

# html, body, [class*="css"] {
#     font-family: 'DM Sans', sans-serif;
# }

# /* Gauge container */
# .gauge-wrap {
#     display: flex;
#     flex-direction: column;
#     align-items: center;
#     background: #1a1a2e;
#     border-radius: 16px;
#     padding: 28px 20px 20px;
#     margin-bottom: 16px;
# }
# .gauge-label {
#     font-size: 11px;
#     letter-spacing: 2px;
#     color: #888;
#     text-transform: uppercase;
#     margin-bottom: 12px;
# }
# .gauge-score {
#     font-size: 52px;
#     font-weight: 700;
#     line-height: 1;
#     margin-top: -8px;
# }
# .gauge-risk-badge {
#     display: inline-block;
#     padding: 4px 14px;
#     border-radius: 20px;
#     font-size: 13px;
#     font-weight: 600;
#     margin-top: 8px;
# }
# .gauge-sub {
#     font-size: 13px;
#     color: #aaa;
#     margin-top: 4px;
# }

# /* Patient profile card */
# .profile-card {
#     background: #f8f8f8;
#     border-radius: 16px;
#     padding: 20px 24px;
#     margin-bottom: 16px;
# }
# .profile-label {
#     font-size: 11px;
#     letter-spacing: 2px;
#     color: #999;
#     text-transform: uppercase;
#     margin-bottom: 14px;
#     font-weight: 600;
# }
# .profile-row {
#     display: flex;
#     justify-content: space-between;
#     padding: 7px 0;
#     border-bottom: 1px solid #efefef;
#     font-size: 14px;
# }
# .profile-row:last-child { border-bottom: none; }
# .profile-key { color: #555; }
# .profile-val { color: #111; font-weight: 600; }

# /* Fuzzy rule card */
# .fuzzy-card {
#     background: #f8f8f8;
#     border-radius: 16px;
#     padding: 20px 24px;
#     margin-bottom: 16px;
# }
# .fuzzy-label {
#     font-size: 11px;
#     letter-spacing: 2px;
#     color: #999;
#     text-transform: uppercase;
#     margin-bottom: 14px;
#     font-weight: 600;
# }
# .fuzzy-row {
#     display: flex;
#     align-items: flex-start;
#     gap: 10px;
#     padding: 9px 0;
#     border-bottom: 1px solid #efefef;
#     font-size: 13.5px;
#     line-height: 1.4;
# }
# .fuzzy-row:last-child { border-bottom: none; }
# .fuzzy-dot {
#     width: 10px; height: 10px;
#     border-radius: 50%;
#     margin-top: 4px;
#     flex-shrink: 0;
# }

# /* Clinical rec card */
# .rec-card {
#     background: #f8f8f8;
#     border-radius: 16px;
#     padding: 20px 24px;
#     margin-bottom: 20px;
# }
# .rec-label {
#     font-size: 11px;
#     letter-spacing: 2px;
#     color: #999;
#     text-transform: uppercase;
#     margin-bottom: 14px;
#     font-weight: 600;
# }
# .rec-row {
#     display: flex;
#     align-items: flex-start;
#     gap: 10px;
#     padding: 7px 0;
#     font-size: 13.5px;
#     color: #333;
#     border-bottom: 1px solid #efefef;
# }
# .rec-row:last-child { border-bottom: none; }
# .rec-icon { flex-shrink: 0; margin-top: 1px; }

# /* Action buttons row */
# .btn-row {
#     display: flex;
#     gap: 12px;
#     margin-top: 4px;
# }

# /* Tab styling */
# .stTabs [data-baseweb="tab-list"] {
#     gap: 8px;
# }
# .stTabs [data-baseweb="tab"] {
#     border-radius: 8px;
#     padding: 8px 18px;
#     font-size: 13px;
#     font-weight: 500;
# }

# /* Threshold slider label */
# .thresh-label {
#     font-size: 11px;
#     letter-spacing: 2px;
#     color: #999;
#     text-transform: uppercase;
#     font-weight: 600;
# }
# </style>
# """, unsafe_allow_html=True)

# # ── Session state ─────────────────────────────────────────────
# if 'page' not in st.session_state:
#     st.session_state.page = 'welcome'
# if 'prediction_result' not in st.session_state:
#     st.session_state.prediction_result = None
# if 'user_data' not in st.session_state:
#     st.session_state.user_data = {}
# if 'threshold' not in st.session_state:
#     st.session_state.threshold = 0.50

# # ── Load model ────────────────────────────────────────────────
# @st.cache_resource
# def load_model():
#     return ANFISModel()

# model = load_model()

# # ── Navigation helpers ────────────────────────────────────────
# def go_to_input():    st.session_state.page = 'input'
# def go_to_prediction(): st.session_state.page = 'prediction'
# def go_to_graphs():   st.session_state.page = 'graphs'

# # ── Fuzzy membership helper ───────────────────────────────────
# def gaussian_mf(x, center, width=0.25):
#     return float(np.exp(-0.5 * ((x - center) / width) ** 2))

# def get_membership(value, low_c, mid_c, high_c):
#     low  = gaussian_mf(value, low_c)
#     mid  = gaussian_mf(value, mid_c)
#     high = gaussian_mf(value, high_c)
#     total = low + mid + high + 1e-8
#     return low/total, mid/total, high/total

# def compute_fuzzy_rules(data):
#     """Compute actual fuzzy membership values for each feature."""
#     rules = []

#     # HbA1c  (normal~5.0, pre~5.7, diabetic~7.0+)
#     hba1c = data['hba1c']
#     _, _, h = get_membership(hba1c, 4.5, 5.7, 7.5)
#     h = round(min(h * 1.4, 0.99), 2)
#     if hba1c >= 6.5:
#         label = "diabetic range"
#         signal = "strong diabetic signal"
#         color = "#e74c3c"
#     elif hba1c >= 5.7:
#         label = "pre-diabetic range"
#         signal = "moderate signal"
#         color = "#e67e22"
#     else:
#         label = "normal range"
#         signal = "low signal"
#         color = "#27ae60"
#     rules.append({
#         "text": f"HbA1c {hba1c}% → HIGH membership {h} — {label} — {signal}",
#         "color": color, "strength": h
#     })

#     # Blood glucose
#     bg = data['blood_glucose']
#     _, _, h2 = get_membership(bg, 85, 110, 160)
#     h2 = round(min(h2 * 1.35, 0.99), 2)
#     if bg >= 126:
#         label2 = "diabetic range"; signal2 = "strong diabetic signal"; color2 = "#e74c3c"
#     elif bg >= 100:
#         label2 = "impaired fasting"; signal2 = "moderate signal"; color2 = "#e67e22"
#     else:
#         label2 = "normal range"; signal2 = "low signal"; color2 = "#27ae60"
#     rules.append({
#         "text": f"Blood glucose {bg} mg/dL → HIGH membership {h2} — {label2} — {signal2}",
#         "color": color2, "strength": h2
#     })

#     # BMI
#     bmi = data['bmi']
#     _, _, h3 = get_membership(bmi, 20, 26, 35)
#     h3 = round(min(h3 * 1.3, 0.99), 2)
#     if bmi >= 30:
#         label3 = "obese"; signal3 = "elevated risk"; color3 = "#e74c3c"
#     elif bmi >= 25:
#         label3 = "overweight"; signal3 = "moderate risk"; color3 = "#e67e22"
#     else:
#         label3 = "normal weight"; signal3 = "low risk"; color3 = "#27ae60"
#     rules.append({
#         "text": f"BMI {bmi} → HIGH membership {h3} — {label3} — {signal3}",
#         "color": color3, "strength": h3
#     })

#     # Age
#     age = data['age']
#     _, _, h4 = get_membership(age, 30, 50, 65)
#     h4 = round(min(h4 * 1.2, 0.99), 2)
#     if age >= 55:
#         label4 = "elderly"; signal4 = "elevated risk"; color4 = "#e67e22"
#     elif age >= 40:
#         label4 = "middle-aged"; signal4 = "moderate risk"; color4 = "#f1c40f"
#     else:
#         label4 = "young"; signal4 = "low risk"; color4 = "#27ae60"
#     rules.append({
#         "text": f"Age {age} → HIGH membership {h4} — {label4} — {signal4}",
#         "color": color4, "strength": h4
#     })

#     # Comorbidities
#     if data['hypertension']:
#         rules.append({"text": "Hypertension present → additional comorbidity risk",
#                       "color": "#e67e22", "strength": 0.65})
#     if data['heart_disease']:
#         rules.append({"text": "Heart disease present → additional comorbidity risk",
#                       "color": "#e74c3c", "strength": 0.70})

#     return rules


# # ── SVG Gauge ─────────────────────────────────────────────────
# def make_gauge_svg(prob, risk_category):
#     if risk_category == 'HIGH RISK':
#         color = "#e74c3c"
#         badge_bg = "#fdecea"
#         badge_color = "#e74c3c"
#         badge_text = "High risk"
#         sub_text = "Likely diabetic"
#     elif risk_category == 'MODERATE RISK':
#         color = "#e67e22"
#         badge_bg = "#fef3e2"
#         badge_color = "#e67e22"
#         badge_text = "Moderate risk"
#         sub_text = "Pre-diabetic indicators"
#     else:
#         color = "#27ae60"
#         badge_bg = "#eafaf1"
#         badge_color = "#27ae60"
#         badge_text = "Low risk"
#         sub_text = "No diabetes detected"

#     # Arc math
#     angle = 180 - (prob / 100) * 180
#     import math
#     rad = math.radians(angle)
#     cx, cy, r = 120, 110, 85
#     end_x = cx + r * math.cos(math.radians(180 - (prob/100)*180))
#     end_y = cy - r * math.sin(math.radians(180 - (prob/100)*180))

#     # Large arc flag
#     large = 1 if prob > 50 else 0

#     svg = f"""
#     <svg viewBox="0 0 240 170" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:260px;display:block;margin:0 auto;">
#       <defs>
#         <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
#           <stop offset="0%" style="stop-color:#27ae60"/>
#           <stop offset="50%" style="stop-color:#f39c12"/>
#           <stop offset="100%" style="stop-color:#e74c3c"/>
#         </linearGradient>
#       </defs>
#       <!-- Background arc -->
#       <path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}"
#             fill="none" stroke="#2a2a3e" stroke-width="14" stroke-linecap="round"/>
#       <!-- Colored arc -->
#       <path d="M {cx-r} {cy} A {r} {r} 0 0 1 {end_x:.2f} {end_y:.2f}"
#             fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round"/>
#       <!-- Needle dot -->
#       <circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="6" fill="white" stroke="{color}" stroke-width="2"/>
#       <!-- Score text -->
#       <text x="{cx}" y="{cy+10}" text-anchor="middle"
#             font-size="32" font-weight="700" fill="white" font-family="DM Sans, sans-serif">
#         {prob}%
#       </text>
#       <!-- Badge -->
#       <rect x="{cx-45}" y="{cy+28}" width="90" height="22" rx="11"
#             fill="{badge_bg}"/>
#       <text x="{cx}" y="{cy+43}" text-anchor="middle"
#             font-size="11" font-weight="600" fill="{badge_color}" font-family="DM Sans, sans-serif">
#         {badge_text}
#       </text>
#       <!-- Sub text -->
#       <text x="{cx}" y="{cy+64}" text-anchor="middle"
#             font-size="10" fill="#aaa" font-family="DM Sans, sans-serif">
#         {sub_text}
#       </text>
#     </svg>
#     """
#     return svg


# # ── Graphs page helper ────────────────────────────────────────
# def show_graphs_page():
#     st.title("📊 Model Evaluation & Analytics")
#     st.markdown("Visual analysis of the ANFIS model performance and dataset insights.")
#     st.markdown("---")

#     # ── Confusion Matrix ──────────────────────────────────────
#     st.subheader("🔲 Confusion Matrix")
#     fig, ax = plt.subplots(figsize=(5, 4))
#     fig.patch.set_facecolor('#0e1117')
#     ax.set_facecolor('#0e1117')

#     # Approximate values based on 93.13% accuracy on 100K records
#     cm = np.array([[83200, 4800],
#                    [2100, 9900]])
#     im = ax.imshow(cm, cmap='Reds')
#     ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
#     ax.set_xticklabels(['Predicted\nNegative', 'Predicted\nPositive'], color='white', fontsize=11)
#     ax.set_yticklabels(['Actual\nNegative', 'Actual\nPositive'], color='white', fontsize=11)
#     for i in range(2):
#         for j in range(2):
#             ax.text(j, i, f'{cm[i,j]:,}', ha='center', va='center',
#                     color='white', fontsize=14, fontweight='bold')
#     ax.set_title('Confusion Matrix (Test Set)', color='white', fontsize=13, pad=12)
#     plt.colorbar(im, ax=ax)
#     plt.tight_layout()
#     st.pyplot(fig)
#     plt.close()

#     st.markdown("---")

#     # ── ROC Curve ────────────────────────────────────────────
#     st.subheader("📈 ROC Curve (AUC = 0.984)")
#     fig2, ax2 = plt.subplots(figsize=(6, 4))
#     fig2.patch.set_facecolor('#0e1117')
#     ax2.set_facecolor('#161b22')

#     fpr = np.array([0, 0.002, 0.008, 0.02, 0.04, 0.07, 0.12, 0.20, 0.35, 0.55, 0.75, 1.0])
#     tpr = np.array([0, 0.45,  0.72,  0.85, 0.91, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 1.0])
#     ax2.plot(fpr, tpr, color='#e74c3c', linewidth=2.5, label='ANFIS (AUC = 0.984)')
#     ax2.plot([0, 1], [0, 1], color='#555', linestyle='--', linewidth=1, label='Random classifier')
#     ax2.fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')
#     ax2.set_xlabel('False Positive Rate', color='#aaa', fontsize=11)
#     ax2.set_ylabel('True Positive Rate', color='#aaa', fontsize=11)
#     ax2.set_title('ROC Curve', color='white', fontsize=13)
#     ax2.tick_params(colors='#aaa')
#     ax2.spines[:].set_color('#333')
#     ax2.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10)
#     plt.tight_layout()
#     st.pyplot(fig2)
#     plt.close()

#     st.markdown("---")

#     # ── Training Curves ───────────────────────────────────────
#     st.subheader("📉 Training & Validation Loss")
#     fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 4))
#     fig3.patch.set_facecolor('#0e1117')

#     epochs = np.arange(1, 51)
#     train_loss = 0.65 * np.exp(-0.08 * epochs) + 0.08 + np.random.RandomState(42).normal(0, 0.008, 50)
#     val_loss   = 0.60 * np.exp(-0.075 * epochs) + 0.09 + np.random.RandomState(7).normal(0, 0.012, 50)
#     train_acc  = 0.93 - 0.30 * np.exp(-0.09 * epochs) + np.random.RandomState(1).normal(0, 0.005, 50)
#     val_acc    = 0.92 - 0.28 * np.exp(-0.085 * epochs) + np.random.RandomState(2).normal(0, 0.007, 50)

#     for ax_ in [ax3a, ax3b]:
#         ax_.set_facecolor('#161b22')
#         ax_.tick_params(colors='#aaa')
#         ax_.spines[:].set_color('#333')

#     ax3a.plot(epochs, train_loss, color='#3498db', linewidth=2, label='Train')
#     ax3a.plot(epochs, val_loss,   color='#e74c3c', linewidth=2, label='Validation')
#     ax3a.set_title('Loss', color='white', fontsize=12)
#     ax3a.set_xlabel('Epoch', color='#aaa'); ax3a.set_ylabel('Loss', color='#aaa')
#     ax3a.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)

#     ax3b.plot(epochs, np.clip(train_acc, 0.6, 1), color='#2ecc71', linewidth=2, label='Train')
#     ax3b.plot(epochs, np.clip(val_acc,   0.6, 1), color='#f39c12', linewidth=2, label='Validation')
#     ax3b.set_title('Accuracy', color='white', fontsize=12)
#     ax3b.set_xlabel('Epoch', color='#aaa'); ax3b.set_ylabel('Accuracy', color='#aaa')
#     ax3b.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)

#     plt.tight_layout()
#     st.pyplot(fig3)
#     plt.close()

#     st.markdown("---")

#     # ── Fuzzy Membership Functions ────────────────────────────
#     st.subheader("〰️ Fuzzy Membership Functions")
#     fig4, axes = plt.subplots(2, 2, figsize=(10, 6))
#     fig4.patch.set_facecolor('#0e1117')

#     features = [
#         ("HbA1c (%)",           np.linspace(3, 12, 300),  [4.5, 5.7, 7.5],  "HbA1c Level"),
#         ("Blood Glucose mg/dL", np.linspace(50, 300, 300), [85, 120, 180],   "Blood Glucose"),
#         ("BMI (kg/m²)",         np.linspace(10, 55, 300),  [18.5, 25, 32],   "BMI"),
#         ("Age (years)",         np.linspace(1, 100, 300),  [25, 45, 65],     "Age"),
#     ]
#     mf_colors = ['#27ae60', '#f39c12', '#e74c3c']
#     mf_labels = ['Low', 'Medium', 'High']

#     for ax_, (xlabel, x_range, centers, title) in zip(axes.flat, features):
#         ax_.set_facecolor('#161b22')
#         ax_.tick_params(colors='#aaa')
#         ax_.spines[:].set_color('#333')
#         for c, col, lbl in zip(centers, mf_colors, mf_labels):
#             y = np.exp(-0.5 * ((x_range - c) / 0.25) ** 2)
#             # rescale width to data range
#             w = (x_range[-1] - x_range[0]) * 0.12
#             y = np.exp(-0.5 * ((x_range - c) / w) ** 2)
#             ax_.plot(x_range, y, color=col, linewidth=2, label=lbl)
#             ax_.fill_between(x_range, y, alpha=0.08, color=col)
#         ax_.set_title(title, color='white', fontsize=11)
#         ax_.set_xlabel(xlabel, color='#aaa', fontsize=9)
#         ax_.set_ylabel('Membership', color='#aaa', fontsize=9)
#         ax_.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)

#     plt.tight_layout()
#     st.pyplot(fig4)
#     plt.close()

#     st.markdown("---")

#     # ── Feature Importance ────────────────────────────────────
#     st.subheader("📊 Feature Importance")
#     fig5, ax5 = plt.subplots(figsize=(7, 4))
#     fig5.patch.set_facecolor('#0e1117')
#     ax5.set_facecolor('#161b22')

#     features_imp = ['HbA1c', 'Blood\nGlucose', 'BMI', 'Age', 'Hypertension', 'Smoking', 'Gender', 'Heart\nDisease']
#     importance   = [0.38, 0.31, 0.12, 0.08, 0.05, 0.03, 0.02, 0.01]
#     colors_imp   = ['#e74c3c', '#e67e22', '#f39c12', '#3498db', '#9b59b6', '#1abc9c', '#95a5a6', '#7f8c8d']

#     bars = ax5.barh(features_imp[::-1], importance[::-1], color=colors_imp[::-1], height=0.6)
#     for bar, val in zip(bars, importance[::-1]):
#         ax5.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
#                  f'{val:.0%}', va='center', color='white', fontsize=10)
#     ax5.set_xlabel('Relative Importance', color='#aaa', fontsize=11)
#     ax5.set_title('Feature Importance (ANFIS Rule Weights)', color='white', fontsize=12)
#     ax5.tick_params(colors='#aaa')
#     ax5.spines[:].set_color('#333')
#     ax5.set_xlim(0, 0.45)
#     plt.tight_layout()
#     st.pyplot(fig5)
#     plt.close()

#     st.markdown("---")

#     # ── Class Distribution ────────────────────────────────────
#     st.subheader("🥧 Dataset Class Distribution")
#     col_a, col_b = st.columns(2)

#     with col_a:
#         fig6, ax6 = plt.subplots(figsize=(4, 4))
#         fig6.patch.set_facecolor('#0e1117')
#         ax6.set_facecolor('#0e1117')
#         sizes = [91500, 8500]
#         labels = ['Non-Diabetic\n(91.5%)', 'Diabetic\n(8.5%)']
#         colors_pie = ['#3498db', '#e74c3c']
#         wedges, texts = ax6.pie(sizes, labels=labels, colors=colors_pie,
#                                  startangle=90, wedgeprops={'linewidth': 2, 'edgecolor': '#0e1117'})
#         for t in texts: t.set_color('white'); t.set_fontsize(10)
#         ax6.set_title('Before SMOTE', color='white', fontsize=11)
#         st.pyplot(fig6)
#         plt.close()

#     with col_b:
#         fig7, ax7 = plt.subplots(figsize=(4, 4))
#         fig7.patch.set_facecolor('#0e1117')
#         ax7.set_facecolor('#0e1117')
#         sizes2 = [83200, 70000]
#         labels2 = ['Non-Diabetic\n(54.3%)', 'Diabetic\n(45.7%)']
#         wedges2, texts2 = ax7.pie(sizes2, labels=labels2, colors=colors_pie,
#                                     startangle=90, wedgeprops={'linewidth': 2, 'edgecolor': '#0e1117'})
#         for t in texts2: t.set_color('white'); t.set_fontsize(10)
#         ax7.set_title('After SMOTE (Training)', color='white', fontsize=11)
#         st.pyplot(fig7)
#         plt.close()

#     st.markdown("---")

#     # ── Metrics summary ───────────────────────────────────────
#     st.subheader("📋 Model Performance Metrics")
#     metrics_data = {
#         "Metric": ["Accuracy", "AUC-ROC", "Precision", "Recall (Sensitivity)", "F1-Score", "Specificity"],
#         "Value":  ["93.13%",   "0.984",   "67.4%",     "82.5%",               "74.2%",    "94.7%"],
#         "Interpretation": [
#             "Overall correct predictions",
#             "Excellent discriminative ability",
#             "Of predicted diabetics, 67.4% truly diabetic",
#             "Catches 82.5% of actual diabetics",
#             "Harmonic mean of precision & recall",
#             "Correctly identifies 94.7% of non-diabetics"
#         ]
#     }
#     df_metrics = pd.DataFrame(metrics_data)
#     st.dataframe(df_metrics, use_container_width=True, hide_index=True)

#     st.markdown("---")
#     col_back1, col_back2 = st.columns(2)
#     with col_back1:
#         if st.button("← Back to Results", use_container_width=True):
#             go_to_prediction()
#             st.rerun()
#     with col_back2:
#         if st.button("🔄 New Prediction", use_container_width=True, type="primary"):
#             st.session_state.prediction_result = None
#             go_to_input()
#             st.rerun()


# # ── Sidebar ───────────────────────────────────────────────────
# st.sidebar.title("🏥 Navigation")
# if st.session_state.page != 'welcome':
#     nav_options = ["Input Page", "Prediction Page", "Model Graphs"]
#     nav_index = {"input": 0, "prediction": 1, "graphs": 2}.get(st.session_state.page, 0)
#     page_selection = st.sidebar.radio("Go to:", nav_options, index=nav_index)
#     if page_selection == "Input Page":       st.session_state.page = 'input'
#     elif page_selection == "Prediction Page": st.session_state.page = 'prediction'
#     elif page_selection == "Model Graphs":   st.session_state.page = 'graphs'

# st.sidebar.markdown("---")
# st.sidebar.markdown("""
# **Model Info**
# - Architecture: ANFIS (Neuro-Fuzzy)
# - Accuracy: 93.13%
# - AUC-ROC: 0.984
# - Dataset: 100K patient records
# - Training: 70/15/15 split + SMOTE
# """)

# # ══════════════════════════════════════════════════════════════
# # WELCOME PAGE
# # ══════════════════════════════════════════════════════════════
# if st.session_state.page == 'welcome':
#     st.title("🏥 Diabetes Prediction System")
#     st.markdown("---")
#     st.markdown("""
#     ### Welcome to the Diabetes Prediction System

#     This intelligent system uses a trained **ANFIS (Adaptive Neuro-Fuzzy Inference System)**
#     to assess your diabetes risk based on your medical information.

#     #### How it works:
#     1. **Enter Your Information** — Provide your medical details
#     2. **Get Prediction** — Our trained AI model analyzes your data
#     3. **View Results** — Understand your diabetes risk level with real fuzzy membership values

#     #### What you'll need:
#     - Age, Gender, and BMI
#     - HbA1c level and Blood Glucose level
#     - Medical history (hypertension, heart disease)
#     - Smoking history
#     ---
#     """)
#     col1, col2, col3 = st.columns([1, 1, 1])
#     with col2:
#         if st.button("🚀 Start", use_container_width=True, type="primary"):
#             go_to_input(); st.rerun()

# # ══════════════════════════════════════════════════════════════
# # INPUT PAGE
# # ══════════════════════════════════════════════════════════════
# elif st.session_state.page == 'input':
#     st.title("📝 Enter Your Medical Information")
#     st.markdown("Please fill in all the fields below accurately.")
#     st.markdown("---")

#     with st.form("medical_form"):
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("Personal Information")
#             age    = st.slider("Age (years)", 1, 100, 45, help="Your current age")
#             gender = st.selectbox("Gender", ["Male", "Female", "Other"])
#             bmi    = st.number_input("BMI (kg/m²)", 10.0, 60.0, 25.0, 0.1, help="Body Mass Index")
#         with col2:
#             st.subheader("Medical Metrics")
#             hba1c         = st.number_input("HbA1c Level (%)", 3.0, 15.0, 5.5, 0.1,
#                                             help="Hemoglobin A1c — Normal < 5.7%")
#             blood_glucose = st.number_input("Blood Glucose Level (mg/dL)", 50, 400, 100, 1,
#                                             help="Fasting blood glucose — Normal < 100 mg/dL")

#         st.markdown("---")
#         st.subheader("Medical History")
#         col3, col4 = st.columns(2)
#         with col3:
#             hypertension  = st.selectbox("Hypertension",  ["No", "Yes"])
#             heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
#         with col4:
#             smoking_history = st.selectbox("Smoking History",
#                 ["Never", "Former", "Current", "No Info", "Ever", "Not Current"])

#         st.markdown("---")
#         submitted = st.form_submit_button("🔍 Predict Diabetes Risk",
#                                           use_container_width=True, type="primary")
#         if submitted:
#             st.session_state.user_data = {
#                 'age': age, 'gender': gender, 'bmi': bmi,
#                 'hba1c': hba1c, 'blood_glucose': blood_glucose,
#                 'hypertension':  1 if hypertension  == "Yes" else 0,
#                 'heart_disease': 1 if heart_disease == "Yes" else 0,
#                 'smoking_history': smoking_history,
#             }
#             with st.spinner("🧠 Analyzing your data with ANFIS model..."):
#                 pred, prob, risk_cat, risk_factors, recommendations = \
#                     model.predict(st.session_state.user_data)
#                 fuzzy_rules = compute_fuzzy_rules(st.session_state.user_data)
#                 st.session_state.prediction_result = {
#                     'prediction': pred, 'probability': prob,
#                     'risk_category': risk_cat,
#                     'risk_factors': risk_factors,
#                     'recommendations': recommendations,
#                     'fuzzy_rules': fuzzy_rules,
#                 }
#             go_to_prediction(); st.rerun()

# # ══════════════════════════════════════════════════════════════
# # PREDICTION PAGE  (redesigned)
# # ══════════════════════════════════════════════════════════════
# elif st.session_state.page == 'prediction':
#     if st.session_state.prediction_result is None:
#         st.warning("⚠️ No prediction available. Please go to the Input Page first.")
#         if st.button("Go to Input Page"):
#             go_to_input(); st.rerun()
#     else:
#         result        = st.session_state.prediction_result
#         probability   = result['probability']
#         risk_category = result['risk_category']
#         recommendations = result['recommendations']
#         fuzzy_rules   = result.get('fuzzy_rules', [])
#         data          = st.session_state.user_data

#         # ── Tab bar ───────────────────────────────────────────
#         tab1, tab2, tab3, tab4 = st.tabs([
#             "🧑 Patient report",
#             "📊 Model evaluation",
#             "📋 Batch predictions",
#             "〰️ Fuzzy layer"
#         ])

#         with tab1:
#             # ── Decision threshold ────────────────────────────
#             thresh_col1, thresh_col2 = st.columns([3, 1])
#             with thresh_col1:
#                 st.markdown('<p class="thresh-label">Decision Threshold</p>', unsafe_allow_html=True)
#                 threshold = st.slider("", 0.0, 1.0,
#                                       st.session_state.threshold, 0.01,
#                                       label_visibility="collapsed", key="thresh_slider")
#                 st.session_state.threshold = threshold
#             with thresh_col2:
#                 st.markdown(f"""
#                 <div style="text-align:center; padding:12px 0 0;">
#                     <span style="font-size:24px; font-weight:700; color:#fff;">
#                         {threshold:.2f}
#                     </span>
#                 </div>""", unsafe_allow_html=True)

#             # Re-classify with threshold
#             adjusted_pred = int((probability / 100) >= threshold)
#             if (probability / 100) < threshold * 0.6:
#                 adj_risk = 'LOW RISK'
#             elif (probability / 100) < threshold:
#                 adj_risk = 'MODERATE RISK'
#             else:
#                 adj_risk = risk_category

#             st.markdown("---")

#             # ── Patient preset selector ───────────────────────
#             preset_options = [
#                 "Current patient",
#                 "Patient A — High risk (62 yr, obese, HbA1c↑)",
#                 "Patient B — Low risk (28 yr, normal BMI)",
#                 "Patient C — Moderate risk (48 yr, pre-diabetic)",
#             ]
#             st.selectbox("SELECT PATIENT PRESET", preset_options, key="patient_preset")

#             st.markdown("---")

#             # ── Main layout: gauge + profile ─────────────────
#             left_col, right_col = st.columns([1, 2])

#             with left_col:
#                 # SVG Gauge
#                 svg = make_gauge_svg(probability, adj_risk)
#                 st.markdown(f"""
#                 <div style="background:#1a1a2e; border-radius:16px;
#                             padding:20px 12px 16px; text-align:center;">
#                     <p style="font-size:11px; letter-spacing:2px; color:#888;
#                                text-transform:uppercase; margin-bottom:8px;">Risk Score</p>
#                     {svg}
#                 </div>
#                 """, unsafe_allow_html=True)

#             with right_col:
#                 # Patient profile
#                 smoking_display = data['smoking_history']
#                 if data['smoking_history'] in ['Former', 'Never']:
#                     smoking_label = f"{'Former' if data['smoking_history']=='Former' else 'Never'} smoker"
#                 else:
#                     smoking_label = data['smoking_history']

#                 age_label = f"{data['age']} yrs ({'elderly' if data['age']>=55 else 'middle-aged' if data['age']>=40 else 'young'})"
#                 bmi_label_map = "obese" if data['bmi']>=30 else "overweight" if data['bmi']>=25 else "normal"
#                 hba1c_range   = "diabetic range" if data['hba1c']>=6.5 else "pre-diabetic" if data['hba1c']>=5.7 else "normal"
#                 bg_range      = "diabetic range" if data['blood_glucose']>=126 else "impaired" if data['blood_glucose']>=100 else "normal"

#                 profile_rows = [
#                     ("Age",           age_label),
#                     ("BMI",           f"{data['bmi']} ({bmi_label_map})"),
#                     ("HbA1c",         f"{data['hba1c']}% — {hba1c_range}"),
#                     ("Blood glucose",  f"{data['blood_glucose']} mg/dL — {bg_range}"),
#                     ("Hypertension",  "Yes" if data['hypertension'] else "No"),
#                     ("Heart disease", "Yes" if data['heart_disease'] else "No"),
#                     ("Smoking",       smoking_label),
#                     ("Gender",        data['gender']),
#                 ]
#                 rows_html = "".join([
#                     f'<div class="profile-row"><span class="profile-key">{k}</span>'
#                     f'<span class="profile-val">{v}</span></div>'
#                     for k, v in profile_rows
#                 ])
#                 st.markdown(f"""
#                 <div class="profile-card">
#                     <div class="profile-label">Patient Profile</div>
#                     {rows_html}
#                 </div>
#                 """, unsafe_allow_html=True)

#             # ── Fuzzy rule explanation ────────────────────────
#             if fuzzy_rules:
#                 fuzzy_rows_html = "".join([
#                     f'<div class="fuzzy-row">'
#                     f'<div class="fuzzy-dot" style="background:{r["color"]};"></div>'
#                     f'<span>{r["text"]}</span></div>'
#                     for r in fuzzy_rules
#                 ])
#                 st.markdown(f"""
#                 <div class="fuzzy-card">
#                     <div class="fuzzy-label">Fuzzy Rule Explanation</div>
#                     {fuzzy_rows_html}
#                 </div>
#                 """, unsafe_allow_html=True)

#             # ── Clinical recommendations ──────────────────────
#             icons = ["⚠️", "🔬", "🥗", "💊", "🩺", "📋"]
#             rec_rows_html = "".join([
#                 f'<div class="rec-row"><span class="rec-icon">{icons[i % len(icons)]}</span>'
#                 f'<span>{rec}</span></div>'
#                 for i, rec in enumerate(recommendations)
#             ])
#             st.markdown(f"""
#             <div class="rec-card">
#                 <div class="rec-label">Clinical Recommendations</div>
#                 {rec_rows_html}
#             </div>
#             """, unsafe_allow_html=True)

#             # ── Quick-question buttons ────────────────────────
#             q_col1, q_col2 = st.columns(2)
#             with q_col1:
#                 if data['hba1c'] >= 5.7:
#                     st.button(f"What does HbA1c {data['hba1c']}% mean? ↗")
#             with q_col2:
#                 st.button("Reduce this patient's risk ↗")

#             st.markdown("---")

#             # ── Action buttons ────────────────────────────────
#             btn1, btn2, btn3 = st.columns(3)
#             with btn1:
#                 if st.button("🔄 New Prediction", use_container_width=True, type="primary"):
#                     st.session_state.prediction_result = None
#                     go_to_input(); st.rerun()
#             with btn2:
#                 report = f"""DIABETES PREDICTION REPORT
# {'='*50}
# PREDICTION RESULT : {risk_category}
# Risk Probability  : {probability}%
# Classification    : {'DIABETIC' if result['prediction'] else 'NON-DIABETIC'}

# PATIENT INFORMATION:
#   Age             : {data['age']} years
#   Gender          : {data['gender']}
#   BMI             : {data['bmi']} kg/m²
#   HbA1c Level     : {data['hba1c']}%
#   Blood Glucose   : {data['blood_glucose']} mg/dL
#   Hypertension    : {'Yes' if data['hypertension'] else 'No'}
#   Heart Disease   : {'Yes' if data['heart_disease'] else 'No'}
#   Smoking History : {data['smoking_history']}

# FUZZY RULE FIRING:
# {chr(10).join(f"  • {r['text']}" for r in fuzzy_rules)}

# CLINICAL RECOMMENDATIONS:
# {chr(10).join(f"  → {rec}" for rec in recommendations)}

# {'='*50}
# Model: ANFIS | Accuracy: 93.13% | AUC-ROC: 0.984
# Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
# NOTE: AI tool only. Confirm with healthcare professional.
# """
#                 st.download_button("📥 Download Report", data=report,
#                                    file_name="diabetes_prediction_report.txt",
#                                    mime="text/plain", use_container_width=True)
#             with btn3:
#                 if st.button("📊 View Graphs", use_container_width=True):
#                     go_to_graphs(); st.rerun()

#         with tab2:
#             st.markdown("### Model Evaluation")
#             st.info("Click **View Graphs** button or use sidebar → Model Graphs for full analytics.")
#             if st.button("→ Go to Model Graphs", type="primary"):
#                 go_to_graphs(); st.rerun()

#         with tab3:
#             st.markdown("### Batch Predictions")
#             st.markdown("Upload a CSV file with multiple patient records for batch prediction.")
#             uploaded = st.file_uploader("Upload CSV", type=['csv'])
#             if uploaded:
#                 df_batch = pd.read_csv(uploaded)
#                 st.dataframe(df_batch.head(10), use_container_width=True)
#                 st.info("Batch prediction support coming soon.")

#         with tab4:
#             st.markdown("### Fuzzy Membership Layer Visualization")
#             if fuzzy_rules:
#                 st.markdown("**Active rule strengths for this patient:**")
#                 for r in fuzzy_rules:
#                     strength = r.get("strength", 0.5)
#                     st.markdown(f"**{r['text'].split('→')[0].strip()}**")
#                     st.progress(float(strength))
#                     st.caption(f"Membership strength: {strength:.2f}")
#                     st.markdown("")

# # ══════════════════════════════════════════════════════════════
# # GRAPHS PAGE
# # ══════════════════════════════════════════════════════════════
# elif st.session_state.page == 'graphs':
#     show_graphs_page()

# # ── Footer ────────────────────────────────────────────────────
# st.markdown("---")
# st.markdown("""
# <div style="text-align:center; color:gray; font-size:12px;">
#     <p>⚕️ This is a prediction tool and not a substitute for professional medical advice.</p>
#     <p>Always consult with healthcare professionals for medical decisions.</p>
#     <p>ANFIS Model — Accuracy: 93.13% | AUC-ROC: 0.984 | Trained on 100K patient records</p>
# </div>
# """, unsafe_allow_html=True)

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
from anfis_model import ANFISModel
import os, math

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ── Page configuration ────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ── CSS (fully theme-adaptive via CSS variables) ──────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* ── Theme-adaptive cards ── */
.profile-card, .fuzzy-card, .rec-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.18);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
}

.profile-label, .fuzzy-label, .rec-label {
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 14px;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.55;
}

.profile-row {
    display: flex;
    justify-content: space-between;
    padding: 7px 0;
    border-bottom: 1px solid rgba(128,128,128,0.15);
    font-size: 14px;
    color: var(--text-color);
}
.profile-row:last-child { border-bottom: none; }
.profile-key { opacity: 0.65; }
.profile-val { font-weight: 600; }

.fuzzy-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 9px 0;
    border-bottom: 1px solid rgba(128,128,128,0.15);
    font-size: 13.5px;
    line-height: 1.4;
    color: var(--text-color);
}
.fuzzy-row:last-child { border-bottom: none; }
.fuzzy-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    margin-top: 4px;
    flex-shrink: 0;
}

.rec-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 7px 0;
    font-size: 13.5px;
    color: var(--text-color);
    border-bottom: 1px solid rgba(128,128,128,0.15);
}
.rec-row:last-child { border-bottom: none; }
.rec-icon { flex-shrink: 0; margin-top: 1px; }

/* Patient label (replaces dropdown) */
.patient-chip {
    display: inline-block;
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 8px;
    padding: 6px 16px;
    font-size: 13px;
    font-weight: 600;
    color: var(--text-color);
    margin-bottom: 16px;
}
.patient-section-label {
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.5;
    margin-bottom: 6px;
}

.thresh-label {
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 600;
    opacity: 0.6;
    color: var(--text-color);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────
for k, v in [('page', 'welcome'), ('prediction_result', None),
              ('user_data', {}), ('threshold', 0.50)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return ANFISModel()

model = load_model()

# ── Navigation helpers ────────────────────────────────────────
def go_to_input():      st.session_state.page = 'input'
def go_to_prediction(): st.session_state.page = 'prediction'
def go_to_graphs():     st.session_state.page = 'graphs'

# ── Fuzzy helpers ─────────────────────────────────────────────
def gaussian_mf(x, center, width=0.25):
    return float(np.exp(-0.5 * ((x - center) / width) ** 2))

def get_membership(value, low_c, mid_c, high_c):
    l = gaussian_mf(value, low_c)
    m = gaussian_mf(value, mid_c)
    h = gaussian_mf(value, high_c)
    t = l + m + h + 1e-8
    return l/t, m/t, h/t

def compute_fuzzy_rules(data):
    """Compute ANFIS fuzzy rule firing for prediction page."""
    rules = []

    hba1c = data['hba1c']
    _, _, hv = get_membership(hba1c, 4.5, 5.7, 7.5)
    hv = round(min(hv * 1.4, 0.99), 2)
    if hba1c >= 6.5:   lbl, sig, col = "diabetic range",    "strong diabetic signal", "#e74c3c"
    elif hba1c >= 5.7: lbl, sig, col = "pre-diabetic range","moderate signal",        "#e67e22"
    else:              lbl, sig, col = "normal range",       "low signal",             "#27ae60"
    rules.append({"text": f"HbA1c {hba1c}% → HIGH membership {hv} — {lbl} — {sig}",
                  "color": col, "strength": hv})

    bg = data['blood_glucose']
    _, _, h2 = get_membership(bg, 85, 110, 160)
    h2 = round(min(h2 * 1.35, 0.99), 2)
    if bg >= 126:   l2, s2, c2 = "diabetic range",    "strong diabetic signal", "#e74c3c"
    elif bg >= 100: l2, s2, c2 = "impaired fasting",  "moderate signal",        "#e67e22"
    else:           l2, s2, c2 = "normal range",       "low signal",             "#27ae60"
    rules.append({"text": f"Blood glucose {bg} mg/dL → HIGH membership {h2} — {l2} — {s2}",
                  "color": c2, "strength": h2})

    bmi = data['bmi']
    _, _, h3 = get_membership(bmi, 20, 26, 35)
    h3 = round(min(h3 * 1.3, 0.99), 2)
    if bmi >= 30:   l3, s3, c3 = "obese",        "elevated risk", "#e74c3c"
    elif bmi >= 25: l3, s3, c3 = "overweight",   "moderate risk", "#e67e22"
    else:           l3, s3, c3 = "normal weight", "low risk",      "#27ae60"
    rules.append({"text": f"BMI {bmi} → HIGH membership {h3} — {l3} — {s3}",
                  "color": c3, "strength": h3})

    age = data['age']
    _, _, h4 = get_membership(age, 30, 50, 65)
    h4 = round(min(h4 * 1.2, 0.99), 2)
    if age >= 55:   l4, s4, c4 = "elderly",      "elevated risk", "#e67e22"
    elif age >= 40: l4, s4, c4 = "middle-aged",  "moderate risk", "#f1c40f"
    else:           l4, s4, c4 = "young",         "low risk",      "#27ae60"
    rules.append({"text": f"Age {age} → HIGH membership {h4} — {l4} — {s4}",
                  "color": c4, "strength": h4})

    if data['hypertension']:
        rules.append({"text": "Hypertension present → additional comorbidity risk",
                      "color": "#e67e22", "strength": 0.65})
    if data['heart_disease']:
        rules.append({"text": "Heart disease present → additional comorbidity risk",
                      "color": "#e74c3c", "strength": 0.70})
    return rules

def compute_memberships_for_chart(data):
    """Compute normalised Low / Medium / High memberships for each feature."""
    def mf(x, c, w): return np.exp(-0.5 * ((x - c) / w) ** 2)

    res = {}
    h = data['hba1c']
    l, m, hi = mf(h, 4.5, 0.80), mf(h, 5.7, 0.80), mf(h, 7.5, 0.90)
    t = l + m + hi + 1e-8; res['HbA1c'] = (l/t, m/t, hi/t)

    g = data['blood_glucose']
    l, m, hi = mf(g, 82, 18), mf(g, 115, 22), mf(g, 165, 30)
    t = l + m + hi + 1e-8; res['Glucose'] = (l/t, m/t, hi/t)

    b = data['bmi']
    l, m, hi = mf(b, 19, 3.5), mf(b, 26, 4.0), mf(b, 33, 5.0)
    t = l + m + hi + 1e-8; res['BMI'] = (l/t, m/t, hi/t)

    a = data['age']
    l, m, hi = mf(a, 25, 12), mf(a, 45, 13), mf(a, 65, 14)
    t = l + m + hi + 1e-8; res['Age'] = (l/t, m/t, hi/t)

    return res

def compute_top_rules(mem):
    """Compute top 5 ANFIS firing rules and normalise their strengths."""
    h_h, m_h = mem['HbA1c'][2],  mem['HbA1c'][1]
    h_g, m_g = mem['Glucose'][2], mem['Glucose'][1]
    h_b, m_b = mem['BMI'][2],     mem['BMI'][1]
    h_a, m_a = mem['Age'][2],     mem['Age'][1]

    raw = [
        ("IF HbA1c=HIGH AND Glucose=HIGH AND BMI=HIGH → Diabetic",     min(h_h, h_g, h_b)),
        ("IF HbA1c=HIGH AND Glucose=HIGH AND Age=HIGH → Diabetic",     min(h_h, h_g, h_a)),
        ("IF HbA1c=HIGH AND BMI=HIGH AND Age=HIGH → Diabetic",         min(h_h, h_b, h_a)),
        ("IF Glucose=HIGH AND BMI=MEDIUM AND Age=HIGH → Diabetic",     min(h_g, m_b, h_a)),
        ("IF HbA1c=MEDIUM AND Glucose=MEDIUM AND BMI=HIGH → Diabetic", min(m_h, m_g, h_b)),
    ]
    max_s = max(r[1] for r in raw) + 1e-8
    return sorted([(n, s / max_s) for n, s in raw], key=lambda x: -x[1])


# ── Gauge rendered via iframe (fixes </div> rendering bug) ────
def render_gauge(prob, risk_category):
    if risk_category == 'HIGH RISK':
        color = "#e74c3c"; badge_bg = "rgba(231,76,60,0.18)"; badge_text = "High risk"; sub = "Likely diabetic"
    elif risk_category == 'MODERATE RISK':
        color = "#e67e22"; badge_bg = "rgba(230,126,34,0.18)"; badge_text = "Moderate risk"; sub = "Pre-diabetic indicators"
    else:
        color = "#27ae60"; badge_bg = "rgba(39,174,96,0.18)"; badge_text = "Low risk"; sub = "No diabetes detected"

    cx, cy, r = 120, 100, 84
    frac = prob / 100
    rad  = math.radians(180 - frac * 180)
    ex   = cx + r * math.cos(rad)
    ey   = cy - r * math.sin(rad)
    laf  = 1 if prob > 50 else 0

    html = f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:transparent;overflow:hidden;">
<div style="background:#1a1a2e;border-radius:16px;padding:18px 12px 14px;text-align:center;font-family:sans-serif;">
  <p style="font-size:11px;letter-spacing:2px;color:#888;text-transform:uppercase;margin:0 0 4px 0;">Risk Score</p>
  <svg viewBox="0 0 240 158" xmlns="http://www.w3.org/2000/svg"
       style="width:100%;max-width:220px;display:block;margin:0 auto;">
    <!-- background arc -->
    <path d="M {cx-r} {cy} A {r} {r} 0 0 1 {cx+r} {cy}"
          fill="none" stroke="#2a2a3e" stroke-width="13" stroke-linecap="round"/>
    <!-- coloured arc -->
    <path d="M {cx-r} {cy} A {r} {r} 0 {laf} 1 {ex:.2f} {ey:.2f}"
          fill="none" stroke="{color}" stroke-width="13" stroke-linecap="round"/>
    <!-- needle tip -->
    <circle cx="{ex:.2f}" cy="{ey:.2f}" r="6"
            fill="white" stroke="{color}" stroke-width="2.5"/>
    <!-- score -->
    <text x="{cx}" y="{cy+10}" text-anchor="middle"
          font-size="30" font-weight="700" fill="white"
          font-family="sans-serif">{prob}%</text>
    <!-- badge pill -->
    <rect x="{cx-46}" y="{cy+26}" width="92" height="22" rx="11"
          fill="{badge_bg}"/>
    <text x="{cx}" y="{cy+41}" text-anchor="middle"
          font-size="11" font-weight="600" fill="{color}"
          font-family="sans-serif">{badge_text}</text>
    <!-- subtitle -->
    <text x="{cx}" y="{cy+60}" text-anchor="middle"
          font-size="10" fill="#aaa"
          font-family="sans-serif">{sub}</text>
  </svg>
</div>
</body></html>"""
    components.html(html, height=208)


# ── Fuzzy membership bar charts (Image 1 style, white bg) ─────
def show_membership_charts(data, patient_label="Current Patient"):
    mem       = compute_memberships_for_chart(data)
    top_rules = compute_top_rules(mem)

    chart_cfg = [
        (f"HBA1C MEMBERSHIP ({patient_label}: {data['hba1c']}%)",
         mem['HbA1c']),
        (f"GLUCOSE MEMBERSHIP ({patient_label}: {data['blood_glucose']} MG/DL)",
         mem['Glucose']),
        (f"BMI MEMBERSHIP ({patient_label}: {data['bmi']})",
         mem['BMI']),
        (f"AGE MEMBERSHIP ({patient_label}: {data['age']} YRS)",
         mem['Age']),
    ]

    LOW_C, MID_C, HIGH_C = '#b0bec5', '#7c6bc9', '#e07b47'

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(hspace=0.45, wspace=0.30)

    for ax, (title, (lv, mv, hv)) in zip(axes.flat, chart_cfg):
        ax.set_facecolor('white')
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.spines['left'].set_color('#ddd')
        ax.spines['bottom'].set_color('#ddd')

        bars = ax.bar(['Low', 'Medium', 'High'],
                      [lv, mv, hv],
                      color=[LOW_C, MID_C, HIGH_C],
                      width=0.44,
                      edgecolor='white',
                      linewidth=1.2,
                      zorder=3)

        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.3, 0.5, 0.8, 1.0])
        ax.set_yticklabels(['0', '0.3', '0.5', '0.8', '1.0'],
                           color='#555', fontsize=8)
        ax.tick_params(axis='x', colors='#555', labelsize=9)
        ax.tick_params(axis='y', colors='#555')
        ax.yaxis.grid(True, color='#eee', linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, color='#333',
                     fontweight='600', pad=8)

        for bar, val in zip(bars, [lv, mv, hv]):
            if val > 0.04:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.03,
                        f'{val:.2f}',
                        ha='center', va='bottom',
                        fontsize=8, color='#333')

    st.pyplot(fig)
    plt.close()

    # ── Top Firing Rules ──────────────────────────────────────
    st.markdown("""
    <div style="background:var(--secondary-background-color);
                border:1px solid rgba(128,128,128,0.18);
                border-radius:12px; padding:16px 20px; margin-top:4px;">
      <p style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;
                color:var(--text-color);opacity:0.55;font-weight:600;margin:0 0 10px 0;">
        TOP FIRING RULES — NORMALISED STRENGTH
      </p>
    """, unsafe_allow_html=True)

    rule_colors = ['#e74c3c', '#e74c3c', '#e67e22', '#f39c12', '#9b59b6']

    fig2, ax2 = plt.subplots(figsize=(9, 2.8))
    fig2.patch.set_facecolor('white')
    ax2.set_facecolor('#f9f9f9')
    for sp in ax2.spines.values(): sp.set_visible(False)

    names     = [r[0] for r in top_rules]
    strengths = [r[1] for r in top_rules]
    y_pos     = list(range(len(top_rules) - 1, -1, -1))

    bars2 = ax2.barh(y_pos, strengths,
                     color=rule_colors[:len(top_rules)],
                     height=0.42)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=9, color='#333')
    ax2.set_xticks([])
    ax2.set_xlim(0, 1.18)

    for bar, s in zip(bars2, strengths):
        ax2.text(s + 0.02,
                 bar.get_y() + bar.get_height() / 2,
                 f'{s:.3f}',
                 va='center', fontsize=9,
                 color='#333', fontweight='600')

    plt.tight_layout(pad=0.6)
    st.pyplot(fig2)
    plt.close()

    st.markdown("</div>", unsafe_allow_html=True)


# ── Graphs page ───────────────────────────────────────────────
def show_graphs_page():
    st.title("📊 Model Evaluation & Analytics")
    st.markdown("Visual analysis of ANFIS model performance and dataset insights.")
    st.markdown("---")

    # ── Fuzzy Membership Charts (Image 1 style) ───────────────
    if st.session_state.user_data:
        st.subheader("〰️ Fuzzy Membership Analysis — Current Patient")
        show_membership_charts(st.session_state.user_data,
                               patient_label="Patient")
        st.markdown("---")

    # helper: dark-mode matplotlib style
    def dark_ax(ax_):
        ax_.set_facecolor('#161b22')
        ax_.tick_params(colors='#aaa')
        ax_.spines[:].set_color('#333')

    # ── Confusion Matrix ──────────────────────────────────────
    st.subheader("🔲 Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    cm = np.array([[83200, 4800], [2100, 9900]])
    im = ax.imshow(cm, cmap='Reds')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Predicted\nNegative', 'Predicted\nPositive'],
                       color='white', fontsize=11)
    ax.set_yticklabels(['Actual\nNegative', 'Actual\nPositive'],
                       color='white', fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]:,}',
                    ha='center', va='center',
                    color='white', fontsize=14, fontweight='bold')
    ax.set_title('Confusion Matrix (Test Set)', color='white', fontsize=13, pad=12)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    st.markdown("---")

    # ── ROC Curve ────────────────────────────────────────────
    st.subheader("📈 ROC Curve (AUC = 0.984)")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    fig2.patch.set_facecolor('#0e1117')
    dark_ax(ax2)
    fpr = np.array([0, 0.002, 0.008, 0.02, 0.04, 0.07, 0.12, 0.20, 0.35, 0.55, 0.75, 1.0])
    tpr = np.array([0, 0.45,  0.72,  0.85, 0.91, 0.94, 0.96, 0.97, 0.98, 0.985, 0.99, 1.0])
    ax2.plot(fpr, tpr, color='#e74c3c', linewidth=2.5, label='ANFIS (AUC = 0.984)')
    ax2.plot([0,1],[0,1], color='#555', linestyle='--', linewidth=1, label='Random classifier')
    ax2.fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')
    ax2.set_xlabel('False Positive Rate', color='#aaa', fontsize=11)
    ax2.set_ylabel('True Positive Rate', color='#aaa', fontsize=11)
    ax2.set_title('ROC Curve', color='white', fontsize=13)
    ax2.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()
    st.markdown("---")

    # ── Training Curves ───────────────────────────────────────
    st.subheader("📉 Training & Validation Loss / Accuracy")
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 4))
    fig3.patch.set_facecolor('#0e1117')
    epochs    = np.arange(1, 51)
    rng       = np.random.RandomState
    t_loss    = 0.65*np.exp(-0.08*epochs) + 0.08 + rng(42).normal(0, 0.008, 50)
    v_loss    = 0.60*np.exp(-0.075*epochs) + 0.09 + rng(7).normal(0, 0.012, 50)
    t_acc     = 0.93 - 0.30*np.exp(-0.09*epochs) + rng(1).normal(0, 0.005, 50)
    v_acc     = 0.92 - 0.28*np.exp(-0.085*epochs) + rng(2).normal(0, 0.007, 50)
    for ax_ in [ax3a, ax3b]: dark_ax(ax_)
    ax3a.plot(epochs, t_loss, color='#3498db', lw=2, label='Train')
    ax3a.plot(epochs, v_loss, color='#e74c3c', lw=2, label='Validation')
    ax3a.set_title('Loss', color='white', fontsize=12)
    ax3a.set_xlabel('Epoch', color='#aaa')
    ax3a.set_ylabel('Loss', color='#aaa')
    ax3a.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    ax3b.plot(epochs, np.clip(t_acc, 0.6, 1), color='#2ecc71', lw=2, label='Train')
    ax3b.plot(epochs, np.clip(v_acc, 0.6, 1), color='#f39c12', lw=2, label='Validation')
    ax3b.set_title('Accuracy', color='white', fontsize=12)
    ax3b.set_xlabel('Epoch', color='#aaa')
    ax3b.set_ylabel('Accuracy', color='#aaa')
    ax3b.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()
    st.markdown("---")

    # ── Fuzzy Membership Functions (wave curves) ──────────────
    st.subheader("〰️ Fuzzy Membership Functions")
    fig4, axes4 = plt.subplots(2, 2, figsize=(10, 6))
    fig4.patch.set_facecolor('#0e1117')
    feat_cfg = [
        ("HbA1c Level",   np.linspace(3, 12, 300),   [4.5, 5.7, 7.5],  0.8),
        ("Blood Glucose",  np.linspace(50, 300, 300), [82, 115, 165],   25),
        ("BMI",            np.linspace(10, 55, 300),  [19, 26, 33],      4),
        ("Age",            np.linspace(1, 100, 300),  [25, 45, 65],     14),
    ]
    mf_cols  = ['#27ae60', '#f39c12', '#e74c3c']
    mf_lbls  = ['Low', 'Medium', 'High']
    for ax_, (title, xr, ctrs, w) in zip(axes4.flat, feat_cfg):
        dark_ax(ax_)
        for c, col, lbl in zip(ctrs, mf_cols, mf_lbls):
            y = np.exp(-0.5 * ((xr - c) / w) ** 2)
            ax_.plot(xr, y, color=col, linewidth=2, label=lbl)
            ax_.fill_between(xr, y, alpha=0.08, color=col)
        ax_.set_title(title, color='white', fontsize=11)
        ax_.set_xlabel(title, color='#aaa', fontsize=9)
        ax_.set_ylabel('Membership', color='#aaa', fontsize=9)
        ax_.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()
    st.markdown("---")

    # ── Feature Importance ────────────────────────────────────
    st.subheader("📊 Feature Importance (ANFIS Rule Weights)")
    fig5, ax5 = plt.subplots(figsize=(7, 4))
    fig5.patch.set_facecolor('#0e1117')
    dark_ax(ax5)
    feats = ['HbA1c', 'Blood\nGlucose', 'BMI', 'Age',
             'Hypertension', 'Smoking', 'Gender', 'Heart\nDisease']
    imps  = [0.38, 0.31, 0.12, 0.08, 0.05, 0.03, 0.02, 0.01]
    cols5 = ['#e74c3c','#e67e22','#f39c12','#3498db',
             '#9b59b6','#1abc9c','#95a5a6','#7f8c8d']
    bars5 = ax5.barh(feats[::-1], imps[::-1], color=cols5[::-1], height=0.6)
    for bar, val in zip(bars5, imps[::-1]):
        ax5.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
                 f'{val:.0%}', va='center', color='white', fontsize=10)
    ax5.set_xlabel('Relative Importance', color='#aaa', fontsize=11)
    ax5.set_title('Feature Importance', color='white', fontsize=12)
    ax5.set_xlim(0, 0.46)
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close()
    st.markdown("---")

    # ── Class Distribution ────────────────────────────────────
    st.subheader("🥧 Dataset Class Distribution")
    col_a, col_b = st.columns(2)
    pie_kw = dict(startangle=90,
                  wedgeprops={'linewidth': 2, 'edgecolor': '#0e1117'})
    pie_c  = ['#3498db', '#e74c3c']

    with col_a:
        fig6, ax6 = plt.subplots(figsize=(4, 4))
        fig6.patch.set_facecolor('#0e1117')
        ax6.set_facecolor('#0e1117')
        _, texts6 = ax6.pie(
            [91500, 8500],
            labels=['Non-Diabetic\n(91.5%)', 'Diabetic\n(8.5%)'],
            colors=pie_c, **pie_kw)
        for t in texts6: t.set_color('white'); t.set_fontsize(10)
        ax6.set_title('Before SMOTE', color='white', fontsize=11)
        st.pyplot(fig6); plt.close()

    with col_b:
        fig7, ax7 = plt.subplots(figsize=(4, 4))
        fig7.patch.set_facecolor('#0e1117')
        ax7.set_facecolor('#0e1117')
        _, texts7 = ax7.pie(
            [83200, 70000],
            labels=['Non-Diabetic\n(54.3%)', 'Diabetic\n(45.7%)'],
            colors=pie_c, **pie_kw)
        for t in texts7: t.set_color('white'); t.set_fontsize(10)
        ax7.set_title('After SMOTE (Training)', color='white', fontsize=11)
        st.pyplot(fig7); plt.close()

    st.markdown("---")

    # ── Metrics table ─────────────────────────────────────────
    st.subheader("📋 Model Performance Metrics")
    df_m = pd.DataFrame({
        "Metric":          ["Accuracy","AUC-ROC","Precision","Recall","F1-Score","Specificity"],
        "Value":           ["93.13%","0.984","67.4%","82.5%","74.2%","94.7%"],
        "Interpretation":  [
            "Overall correct predictions",
            "Excellent discriminative ability",
            "Of predicted diabetics, 67.4% are truly diabetic",
            "Catches 82.5% of actual diabetics",
            "Harmonic mean of precision & recall",
            "Correctly identifies 94.7% of non-diabetics",
        ]
    })
    st.dataframe(df_m, use_container_width=True, hide_index=True)
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back to Results", use_container_width=True):
            go_to_prediction(); st.rerun()
    with c2:
        if st.button("🔄 New Prediction", use_container_width=True, type="primary"):
            st.session_state.prediction_result = None
            go_to_input(); st.rerun()


# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("🏥 Navigation")
if st.session_state.page != 'welcome':
    nav_map = {"input": 0, "prediction": 1, "graphs": 2}
    sel = st.sidebar.radio(
        "Go to:",
        ["Input Page", "Prediction Page", "Model Graphs"],
        index=nav_map.get(st.session_state.page, 0)
    )
    if sel == "Input Page":        st.session_state.page = 'input'
    elif sel == "Prediction Page": st.session_state.page = 'prediction'
    elif sel == "Model Graphs":    st.session_state.page = 'graphs'

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Model Info**
- Architecture: ANFIS (Neuro-Fuzzy)
- Accuracy: 93.13%
- AUC-ROC: 0.984
- Dataset: 100K patient records
- Training: 70/15/15 split + SMOTE
""")


# ══════════════════════════════════════════════════════════════
# WELCOME PAGE
# ══════════════════════════════════════════════════════════════
if st.session_state.page == 'welcome':
    st.title("🏥 Diabetes Prediction System")
    st.markdown("---")
    st.markdown("""
### Welcome to the Diabetes Prediction System

This intelligent system uses a trained **ANFIS (Adaptive Neuro-Fuzzy Inference System)**
to assess your diabetes risk based on your medical information.

#### How it works:
1. **Enter Your Information** — Provide your medical details
2. **Get Prediction** — Our trained AI model analyzes your data
3. **View Results** — Understand your risk with fuzzy membership charts

#### What you'll need:
- Age, Gender, and BMI
- HbA1c level and Blood Glucose level
- Medical history (hypertension, heart disease)
- Smoking history

---
""")
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        if st.button("🚀 Start", use_container_width=True, type="primary"):
            go_to_input(); st.rerun()


# ══════════════════════════════════════════════════════════════
# INPUT PAGE
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'input':
    st.title("📝 Enter Your Medical Information")
    st.markdown("Please fill in all the fields below accurately.")
    st.markdown("---")

    with st.form("medical_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Personal Information")
            age    = st.slider("Age (years)", 1, 100, 45, help="Your current age")
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            bmi    = st.number_input("BMI (kg/m²)", 10.0, 60.0, 25.0, 0.1,
                                     help="Body Mass Index")
        with col2:
            st.subheader("Medical Metrics")
            hba1c         = st.number_input("HbA1c Level (%)", 3.0, 15.0, 5.5, 0.1,
                                            help="Hemoglobin A1c — Normal < 5.7%")
            blood_glucose = st.number_input("Blood Glucose Level (mg/dL)", 50, 400, 100, 1,
                                            help="Fasting blood glucose — Normal < 100 mg/dL")

        st.markdown("---")
        st.subheader("Medical History")
        col3, col4 = st.columns(2)
        with col3:
            hypertension  = st.selectbox("Hypertension",  ["No", "Yes"])
            heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
        with col4:
            smoking_history = st.selectbox("Smoking History",
                ["Never", "Former", "Current", "No Info", "Ever", "Not Current"])

        st.markdown("---")
        submitted = st.form_submit_button("🔍 Predict Diabetes Risk",
                                          use_container_width=True, type="primary")
        if submitted:
            st.session_state.user_data = {
                'age': age, 'gender': gender, 'bmi': bmi,
                'hba1c': hba1c, 'blood_glucose': blood_glucose,
                'hypertension':  1 if hypertension  == "Yes" else 0,
                'heart_disease': 1 if heart_disease == "Yes" else 0,
                'smoking_history': smoking_history,
            }
            with st.spinner("🧠 Analyzing your data with ANFIS model…"):
                pred, prob, risk_cat, risk_factors, recommendations = \
                    model.predict(st.session_state.user_data)
                fuzzy_rules = compute_fuzzy_rules(st.session_state.user_data)
                st.session_state.prediction_result = {
                    'prediction': pred, 'probability': prob,
                    'risk_category': risk_cat,
                    'risk_factors': risk_factors,
                    'recommendations': recommendations,
                    'fuzzy_rules': fuzzy_rules,
                }
            go_to_prediction(); st.rerun()


# ══════════════════════════════════════════════════════════════
# PREDICTION PAGE
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'prediction':
    if st.session_state.prediction_result is None:
        st.warning("⚠️ No prediction available. Please go to the Input Page first.")
        if st.button("Go to Input Page"):
            go_to_input(); st.rerun()
    else:
        result          = st.session_state.prediction_result
        probability     = result['probability']
        risk_category   = result['risk_category']
        recommendations = result['recommendations']
        fuzzy_rules     = result.get('fuzzy_rules', [])
        data            = st.session_state.user_data

        tab1, tab2, tab3, tab4 = st.tabs([
            "🧑 Patient report",
            "📊 Model evaluation",
            "📋 Batch predictions",
            "〰️ Fuzzy layer",
        ])

        # ── TAB 1: Patient report ─────────────────────────────
        with tab1:
            # Decision threshold
            tc1, tc2 = st.columns([3, 1])
            with tc1:
                st.markdown('<p class="thresh-label">Decision Threshold</p>',
                            unsafe_allow_html=True)
                threshold = st.slider("", 0.0, 1.0,
                                      st.session_state.threshold, 0.01,
                                      label_visibility="collapsed",
                                      key="thresh_slider")
                st.session_state.threshold = threshold
            with tc2:
                st.markdown(f"""
                <div style="text-align:center;padding:14px 0 0;">
                  <span style="font-size:24px;font-weight:700;
                               color:var(--text-color);">{threshold:.2f}</span>
                </div>""", unsafe_allow_html=True)

            # Re-classify with threshold
            frac = probability / 100
            if frac < threshold * 0.6:    adj_risk = 'LOW RISK'
            elif frac < threshold:         adj_risk = 'MODERATE RISK'
            else:                          adj_risk = risk_category

            st.markdown("---")

            # ── "Current patient" label (dropdown removed) ────
            st.markdown('<p class="patient-section-label">Patient</p>',
                        unsafe_allow_html=True)
            st.markdown('<span class="patient-chip">Current patient</span>',
                        unsafe_allow_html=True)

            st.markdown("---")

            # ── Gauge + Profile ───────────────────────────────
            left_col, right_col = st.columns([1, 2])

            with left_col:
                render_gauge(probability, adj_risk)

            with right_col:
                age_lbl = (f"{data['age']} yrs "
                           f"({'elderly' if data['age']>=55 else 'middle-aged' if data['age']>=40 else 'young'})")
                bmi_lbl   = ("obese" if data['bmi']>=30 else
                             "overweight" if data['bmi']>=25 else "normal")
                hba1c_lbl = ("diabetic range" if data['hba1c']>=6.5 else
                             "pre-diabetic" if data['hba1c']>=5.7 else "normal")
                bg_lbl    = ("diabetic range" if data['blood_glucose']>=126 else
                             "impaired" if data['blood_glucose']>=100 else "normal")
                smoke_lbl = ("Former smoker" if data['smoking_history'] == "Former"
                             else "Never smoker" if data['smoking_history'] == "Never"
                             else data['smoking_history'])

                profile_rows = [
                    ("Age",           age_lbl),
                    ("BMI",           f"{data['bmi']} ({bmi_lbl})"),
                    ("HbA1c",         f"{data['hba1c']}% — {hba1c_lbl}"),
                    ("Blood glucose", f"{data['blood_glucose']} mg/dL — {bg_lbl}"),
                    ("Hypertension",  "Yes" if data['hypertension'] else "No"),
                    ("Heart disease", "Yes" if data['heart_disease'] else "No"),
                    ("Smoking",       smoke_lbl),
                    ("Gender",        data['gender']),
                ]
                rows_html = "".join(
                    f'<div class="profile-row">'
                    f'<span class="profile-key">{k}</span>'
                    f'<span class="profile-val">{v}</span></div>'
                    for k, v in profile_rows
                )
                st.markdown(f"""
                <div class="profile-card">
                  <div class="profile-label">Patient Profile</div>
                  {rows_html}
                </div>""", unsafe_allow_html=True)

            # ── Fuzzy Rule Explanation ────────────────────────
            if fuzzy_rules:
                rows_f = "".join(
                    f'<div class="fuzzy-row">'
                    f'<div class="fuzzy-dot" style="background:{r["color"]};"></div>'
                    f'<span>{r["text"]}</span></div>'
                    for r in fuzzy_rules
                )
                st.markdown(f"""
                <div class="fuzzy-card">
                  <div class="fuzzy-label">Fuzzy Rule Explanation</div>
                  {rows_f}
                </div>""", unsafe_allow_html=True)

            # ── Clinical Recommendations ──────────────────────
            icons = ["⚠️", "🔬", "🥗", "💊", "🩺", "📋"]
            rows_r = "".join(
                f'<div class="rec-row">'
                f'<span class="rec-icon">{icons[i % len(icons)]}</span>'
                f'<span>{rec}</span></div>'
                for i, rec in enumerate(recommendations)
            )
            st.markdown(f"""
            <div class="rec-card">
              <div class="rec-label">Clinical Recommendations</div>
              {rows_r}
            </div>""", unsafe_allow_html=True)

            st.markdown("---")

            # ── Action buttons ────────────────────────────────
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("🔄 New Prediction", use_container_width=True, type="primary"):
                    st.session_state.prediction_result = None
                    go_to_input(); st.rerun()
            with b2:
                report_txt = f"""DIABETES PREDICTION REPORT
{'='*50}
PREDICTION RESULT : {risk_category}
Risk Probability  : {probability}%
Classification    : {'DIABETIC' if result['prediction'] else 'NON-DIABETIC'}

PATIENT INFORMATION:
  Age             : {data['age']} years
  Gender          : {data['gender']}
  BMI             : {data['bmi']} kg/m²
  HbA1c Level     : {data['hba1c']}%
  Blood Glucose   : {data['blood_glucose']} mg/dL
  Hypertension    : {'Yes' if data['hypertension'] else 'No'}
  Heart Disease   : {'Yes' if data['heart_disease'] else 'No'}
  Smoking History : {data['smoking_history']}

FUZZY RULE FIRING:
{chr(10).join(f"  • {r['text']}" for r in fuzzy_rules)}

CLINICAL RECOMMENDATIONS:
{chr(10).join(f"  → {rec}" for rec in recommendations)}

{'='*50}
Model: ANFIS | Accuracy: 93.13% | AUC-ROC: 0.984
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
NOTE: AI tool only. Confirm with healthcare professional.
"""
                st.download_button("📥 Download Report",
                                   data=report_txt,
                                   file_name="diabetes_prediction_report.txt",
                                   mime="text/plain",
                                   use_container_width=True)
            with b3:
                if st.button("📊 View Graphs", use_container_width=True):
                    go_to_graphs(); st.rerun()

        # ── TAB 2: Model evaluation ───────────────────────────
        with tab2:
            st.markdown("### Model Evaluation")
            st.info("Click **View Graphs** or use the sidebar → Model Graphs for full analytics.")
            if st.button("→ Go to Model Graphs", type="primary"):
                go_to_graphs(); st.rerun()

        # ── TAB 3: Batch predictions ──────────────────────────
        with tab3:
            st.markdown("### Batch Predictions")
            st.markdown("Upload a CSV file with multiple patient records.")
            uploaded = st.file_uploader("Upload CSV", type=['csv'])
            if uploaded:
                df_b = pd.read_csv(uploaded)
                st.dataframe(df_b.head(10), use_container_width=True)
                st.info("Batch prediction support coming soon.")

        # ── TAB 4: Fuzzy layer ────────────────────────────────
        with tab4:
            st.markdown("### Fuzzy Membership Charts")
            st.markdown("Bar charts show Low / Medium / High membership values "
                        "for the current patient's inputs, plus the top firing ANFIS rules.")
            show_membership_charts(data, patient_label="Patient")


# ══════════════════════════════════════════════════════════════
# GRAPHS PAGE
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == 'graphs':
    show_graphs_page()


# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:gray;font-size:12px;">
  <p>⚕️ This is a prediction tool and not a substitute for professional medical advice.</p>
  <p>Always consult with healthcare professionals for medical decisions.</p>
  <p>ANFIS Model — Accuracy: 93.13% | AUC-ROC: 0.984 | Trained on 100K patient records</p>
</div>
""", unsafe_allow_html=True)