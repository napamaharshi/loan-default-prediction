# 🏦 Loan Default Prediction

## 📌 Overview

This project predicts whether a borrower will default on a loan using machine learning techniques. The objective is to help financial institutions identify high-risk borrowers and reduce potential financial losses.

---

## 🎯 Problem Statement

Loan default prediction is a critical task in the finance industry. Accurately identifying risky borrowers helps improve lending decisions and minimize losses.

---

## 📂 Project Structure

loan-default-prediction/
│
├── data/
│   ├── raw.csv
│   └── processed.csv
│
├── notebooks/
│   └── EDA.ipynb
│
├── src/
│   ├── train.py
│   └── evaluate.py
│
├── artifacts/
│   ├── model.pkl
│   └── scaler.pkl
│
├── README.md
└── requirements.txt

---

## 📊 Exploratory Data Analysis (EDA)

Key insights:

* Dataset is imbalanced (~80% non-default, ~20% default)
* Higher interest rates increase default probability
* Longer loan duration increases risk
* Lower credit grades (D–G) show higher default rates
* High Debt-to-Income (DTI) indicates financial stress
* High credit utilization correlates with defaults

---

## ⚙️ Feature Engineering

Created:

* loan_to_income → loan burden relative to income
* int_term → combined effect of interest rate and loan duration

Removed:

* Redundant features (multicollinearity)
* Low-impact features

---

## 🤖 Models Used

* Logistic Regression (baseline)
* Random Forest
* XGBoost (final model)

---

## 📈 Model Performance

Logistic Regression:

* Recall: ~63%
* ROC-AUC: ~0.70

Random Forest:

* High recall but very low precision

XGBoost (Final Model):

* Recall: ~65%
* ROC-AUC: ~0.72
* Best balance between recall and precision

---

## 🧠 Final Model Selection

XGBoost was selected due to better overall performance and ability to handle class imbalance effectively.

---

##  How to Run

pip install -r requirements.txt
python src/train.py

---

##  Artifacts

* model.pkl → trained XGBoost model
* scaler.pkl → fitted scaler

---

##  Key Learnings

* Feature engineering improves model performance significantly
* Handling class imbalance is critical
* Model selection should consider recall, precision, and ROC-AUC
* Simpler models can sometimes outperform complex ones

---

##  Future Improvements

* Hyperparameter tuning
* Model deployment (Streamlit/Flask)
* Real-time prediction API

---

## Author

Napa Maharshi
