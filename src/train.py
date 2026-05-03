import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from evaluate import evaluate_model

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv("data/processed.csv")

# ==============================
# HANDLE INF / NAN
# ==============================
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)

# ==============================
# SPLIT FEATURES / TARGET
# ==============================
X = df.drop("loan_status", axis=1).astype(float)
y = df["loan_status"]

# ==============================
# TRAIN-TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==============================
# SCALING (for Logistic Regression)
# ==============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 1️ LOGISTIC REGRESSION
# ==============================
log_model = LogisticRegression(class_weight="balanced", max_iter=1000)
log_model.fit(X_train_scaled, y_train)

y_pred_log = log_model.predict(X_test_scaled)
y_prob_log = log_model.predict_proba(X_test_scaled)[:, 1]

evaluate_model(y_test, y_pred_log, y_prob_log, "Logistic Regression")


# ==============================
# 2️ RANDOM FOREST (TUNED)
# ==============================
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

y_prob_rf = rf_model.predict_proba(X_test)[:, 1]
y_pred_rf = (y_prob_rf > 0.3).astype(int)  # threshold tuning

evaluate_model(y_test, y_pred_rf, y_prob_rf, "Random Forest")


# ==============================
# 3 XGBOOST (FINAL MODEL)
# ==============================
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=4,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric='logloss'
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)
y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

evaluate_model(y_test, y_pred_xgb, y_prob_xgb, "XGBoost")


# ==============================
# SAVE FINAL MODEL (XGBOOST)
# ==============================
joblib.dump(xgb_model, "artifacts/model.pkl")
joblib.dump(scaler, "artifacts/scaler.pkl")

print("\n Final model (XGBoost) and scaler saved in artifacts/")