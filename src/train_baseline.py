import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, plot_importance
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
import shap
import joblib

# -----------------------------
# Load cleaned data
# -----------------------------
df = pd.read_csv("data/processed/cleaned.csv")

X = df.drop("collision_severity", axis=1)
y = df["collision_severity"]

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)
import joblib

joblib.dump(X.columns, "models/feature_columns.pkl")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nEncoded Class Mapping:")
for i, class_name in enumerate(label_encoder.classes_):
    print(f"{class_name} -> {i}")

results = []

# ============================================================
# 1️⃣ Logistic Regression
# ============================================================

log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

print("\n===== Logistic Regression =====")
print(classification_report(y_test, y_pred_log))

results.append({
    "Model": "Logistic",
    "Accuracy": accuracy_score(y_test, y_pred_log),
    "Macro F1": f1_score(y_test, y_pred_log, average='macro')
})

# ============================================================
# 2️⃣ Random Forest
# ============================================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    n_jobs=-1,
    class_weight='balanced',
    random_state=42
)

rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n===== Random Forest =====")
print(classification_report(y_test, y_pred_rf))

results.append({
    "Model": "Random Forest",
    "Accuracy": accuracy_score(y_test, y_pred_rf),
    "Macro F1": f1_score(y_test, y_pred_rf, average='macro')
})

# ============================================================
# 3️⃣ XGBoost
# ============================================================

sample_weights = compute_sample_weight('balanced', y_train)
num_classes = len(np.unique(y_train))

xgb_model = XGBClassifier(
    objective='multi:softprob',
    num_class=num_classes,
    eval_metric='mlogloss',
    n_estimators=300,
    learning_rate=0.1,
    max_depth=5,
    tree_method='hist',
    random_state=42
)

xgb_model.fit(X_train, y_train, sample_weight=sample_weights)

y_pred_xgb = xgb_model.predict(X_test)

print("\n===== XGBoost =====")
print(classification_report(y_test, y_pred_xgb))

results.append({
    "Model": "XGBoost",
    "Accuracy": accuracy_score(y_test, y_pred_xgb),
    "Macro F1": f1_score(y_test, y_pred_xgb, average='macro')
})

# ============================================================
# Model Comparison
# ============================================================

results_df = pd.DataFrame(results)
print("\n===== Model Comparison =====")
print(results_df.sort_values(by="Macro F1", ascending=False))

# ============================================================
# Threshold Tuning (Most Severe Class)
# ============================================================

y_prob_xgb = xgb_model.predict_proba(X_test)

# 🔥 Automatically pick MOST SEVERE class
fatal_index = np.max(y_train)   # highest encoded class

print(f"\nUsing class index {fatal_index} as HIGH SEVERITY")

fatal_probs = y_prob_xgb[:, fatal_index]

print("\n===== Threshold Tuning =====")

thresholds = np.arange(0.1, 0.9, 0.1)

for t in thresholds:
    y_custom = y_pred_xgb.copy()
    y_custom[fatal_probs > t] = fatal_index

    recall = recall_score(y_test, y_custom, average=None)[fatal_index]
    precision = precision_score(y_test, y_custom, average=None)[fatal_index]

    print(f"Threshold {t:.2f} → Recall: {recall:.3f}, Precision: {precision:.3f}")

# ============================================================
# Risk Classification System
# ============================================================

def classify_risk(prob):
    if prob > 0.35:
        return "HIGH RISK"
    elif prob > 0.2:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"

risk_labels = [classify_risk(p) for p in fatal_probs]

print("\nSample Risk Predictions:")
print(risk_labels[:10])

# ============================================================
# SHAP Explainability (FIXED + FAST)
# ============================================================

print("\n===== SHAP Explainability =====")

# Step 1: Use smaller sample (faster)
X_sample = X_test.sample(1000, random_state=42)

# Step 2: Create explainer
explainer = shap.TreeExplainer(xgb_model)

# Step 3: Get SHAP values
shap_values = explainer.shap_values(X_sample)

# Step 4: Check format and plot correctly
if isinstance(shap_values, list):
    # Old SHAP format
    shap.summary_plot(shap_values[fatal_index], X_sample)
else:
    # New SHAP format (3D array)
    shap.summary_plot(shap_values[:, :, fatal_index], X_sample)

# ============================================================
# Save Model
# ============================================================

joblib.dump(xgb_model, "models/xgb_model.pkl")
joblib.dump(label_encoder, "models/label_encoder.pkl")

print("\nModel saved successfully.")