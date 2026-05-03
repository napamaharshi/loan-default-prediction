from sklearn.metrics import classification_report, roc_auc_score

def evaluate_model(y_test, y_pred, y_prob, model_name="Model"):
    print(f"\n===== {model_name.upper()} =====")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))