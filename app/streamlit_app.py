import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ==============================
# LOAD MODEL + SCALER
# ==============================
model = joblib.load("artifacts/model.pkl")
scaler = joblib.load("artifacts/scaler.pkl")

# Load sample structure
df_sample = pd.read_csv("data/processed.csv")
feature_template = df_sample.drop("loan_status", axis=1)

st.title("-------- Loan Default Prediction-----------")

st.write("Enter borrower details:")

# ==============================
# USER INPUTS (IMPORTANT FEATURES)
# ==============================
loan_amnt = st.number_input("Loan Amount", min_value=1000.0, value=10000.0)
annual_inc = st.number_input("Annual Income", min_value=1000.0, value=50000.0)
dti = st.slider(
    "Debt-to-Income Ratio (%)",
    min_value=0.0,
    max_value=50.0,
    value=15.0,
    step=0.1
)
revol_util = st.number_input("Revolving Utilization (%)", min_value=0.0, value=30.0)
open_acc=st.selectbox(
    "open credit accounts",
    [0,1,2,3,4,5]
)

# ==============================
# FEATURE ENGINEERING
# ==============================
loan_to_income = loan_amnt / (annual_inc + 1)
int_term = 0  # keep default (since we removed int_rate & term)

# ==============================
# PREPARE INPUT DATA
# ==============================
sample = feature_template.iloc[0].copy()

# Update important fields
sample["loan_amnt"] = loan_amnt
sample["annual_inc"] = annual_inc
sample["dti"] = dti
sample["revol_util"] = revol_util
sample["open_acc"] = open_acc
sample["loan_to_income"] = loan_to_income
sample["int_term"] = int_term

# Convert to array
input_data = sample.values.reshape(1, -1)

# Scale
input_scaled = scaler.transform(input_data)

# ==============================
# PREDICTION
# ==============================
if st.button("Predict"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Result:")

    if prediction == 1:
        st.error(f"⚠️ High Risk of Default ({probability:.2f})")
    else:
        st.success(f"✅ Low Risk (Likely to Repay) ({probability:.2f})")
