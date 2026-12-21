
import os
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/credit_risk_combined.csv"
)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. CREATE VERIFIED TARGET
# --------------------------------------------------

rating_map = {
    "AAA": 0, "AA": 0, "A": 0,
    "BBB": 0, "BB": 0, "B": 0,
    "CCC": 1, "CC": 1, "C": 1, "D": 1
}

df["target"] = df["MScore.2020"].map(rating_map)

if df["target"].isna().any():
    raise ValueError(
        "Missing or unrecognized MScore.2020 ratings found."
    )

df["target"] = df["target"].astype(int)


# --------------------------------------------------
# 3. SELECT FINANCIAL FEATURES
# --------------------------------------------------

features = [
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]


# --------------------------------------------------
# 4. CREATE TRAINING AND VALIDATION SETS
# --------------------------------------------------

train_sheets = [
    "1-20k",
    "20k-40k",
    "40k-60k",
    "60k-80k"
]

validation_sheet = "80k-100k"

train = df[
    df["_source_sheet"].isin(train_sheets)
].copy()

validation = df[
    df["_source_sheet"] == validation_sheet
].copy()

X_train = train[features]
y_train = train["target"]

X_val = validation[features]
y_val = validation["target"]

print("\nTRAINING RECORDS:", len(X_train))
print("VALIDATION RECORDS:", len(X_val))


# --------------------------------------------------
# 5. BUILD RANDOM FOREST PIPELINE
# --------------------------------------------------

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])


# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 7. VALIDATION PROBABILITIES
# --------------------------------------------------

val_probabilities = model.predict_proba(X_val)[:, 1]


# --------------------------------------------------
# 8. SELECT THRESHOLD USING VALIDATION DATA
# --------------------------------------------------

thresholds = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_val, predictions
        )
    })

results_df = pd.DataFrame(results)

print("\nVALIDATION THRESHOLD COMPARISON:")
print(results_df.round(4).to_string(index=False))


# --------------------------------------------------
# 9. SELECT BEST THRESHOLD
# --------------------------------------------------

best_row = results_df.loc[
    results_df["F1"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\nSELECTED THRESHOLD:", best_threshold)

val_predictions = (
    val_probabilities >= best_threshold
).astype(int)


# --------------------------------------------------
# 10. VALIDATION EVALUATION
# --------------------------------------------------

print("\nVALIDATION CONFUSION MATRIX:")
print(confusion_matrix(y_val, val_predictions))

print("\nVALIDATION CLASSIFICATION REPORT:")
from sklearn.metrics import classification_report

print(
    classification_report(
        y_val,
        val_predictions,
        target_names=["Low Risk", "High Risk"],
        digits=4
    )
)

print(
    "Validation ROC-AUC:",
    round(roc_auc_score(y_val, val_probabilities), 4)
)

print(
    "Validation PR-AUC:",
    round(average_precision_score(y_val, val_probabilities), 4)
)


# --------------------------------------------------
# 11. SAVE MODEL AND RESULTS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_financial_only.joblib"
)

results_df.to_csv(
    "reports/validation_threshold_results.csv",
    index=False
)

pd.DataFrame({
    "Actual": y_val.values,
    "Predicted": val_predictions,
    "High_Risk_Probability": val_probabilities
}).to_csv(
    "reports/validation_predictions.csv",
    index=False
)

with open(
    "models/selected_threshold.txt",
    "w"
) as file:
    file.write(str(best_threshold))

print("\nMODEL SAVED SUCCESSFULLY.")
print("SELECTED THRESHOLD SAVED SUCCESSFULLY.")
