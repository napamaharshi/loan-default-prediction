from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and scaler
model = joblib.load("artifacts/model.pkl")
scaler = joblib.load("artifacts/scaler.pkl")

# Load template
df_sample = pd.read_csv("data/processed.csv")
feature_template = df_sample.drop("loan_status", axis=1)

@app.route('/')
def home():
    return "Loan Default Prediction API is running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    sample = feature_template.iloc[0].copy()

    # Update input values
    sample["loan_amnt"] = data.get("loan_amnt", sample["loan_amnt"])
    sample["annual_inc"] = data.get("annual_inc", sample["annual_inc"])
    sample["dti"] = data.get("dti", sample["dti"])
    sample["revol_util"] = data.get("revol_util", sample["revol_util"])
    sample["loan_to_income"] = sample["loan_amnt"] / (sample["annual_inc"] + 1)

    input_data = sample.values.reshape(1, -1)
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    return jsonify({
        "prediction": int(prediction),
        "probability": float(probability)
    })

if __name__ == "__main__":
    app.run(debug=True)