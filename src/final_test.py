
import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)

# 1. Load saved model and threshold
model = joblib.load(
    "models/random_forest_financial_only.joblib"
)

with open("models/selected_threshold.txt", "r") as file:
    threshold = float(file.read())

# 2. Load dataset
df = pd.read_csv(
    "data/processed/credit_risk_combined.csv"
)

# 3. Verified target mapping
rating_map = {
    "AAA": 0, "AA": 0, "A": 0,
    "BBB": 0, "BB": 0, "B": 0,
    "CCC": 1, "CC": 1, "C": 1, "D": 1
}

df["target"] = df["MScore.2020"].map(rating_map)

if df["target"].isna().any():
    raise ValueError("Invalid or missing credit ratings!")

df["target"] = df["target"].astype(int)

# 4. Select final test sheet
test = df[
    df["_source_sheet"] == "100k-121k"
].copy()

features = [
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]

X_test = test[features]
y_test = test["target"]

# 5. Predict
probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

# 6. Evaluate
print("FINAL TEST RECORDS:", len(X_test))
print("SELECTED THRESHOLD:", threshold)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Low Risk", "High Risk"],
        digits=4
    )
)

print(
    "Balanced Accuracy:",
    balanced_accuracy_score(y_test, predictions)
)

print("ROC-AUC:", roc_auc_score(y_test, probabilities))

print(
    "PR-AUC:",
    average_precision_score(y_test, probabilities)
)

# 7. Save final predictions
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions,
    "High_Risk_Probability": probabilities
})

results.to_csv(
    "reports/final_test_predictions.csv",
    index=False
)

print("\nFinal test predictions saved successfully.")
