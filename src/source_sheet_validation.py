
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score
)

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/credit_risk_combined.csv"
)

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 2. CREATE VERIFIED BINARY TARGET
# --------------------------------------------------

rating_map = {
    "AAA": 0,
    "AA": 0,
    "A": 0,
    "BBB": 0,
    "BB": 0,
    "B": 0,
    "CCC": 1,
    "CC": 1,
    "C": 1,
    "D": 1
}

df["target"] = df["MScore.2020"].map(rating_map)

# Check for missing or unrecognized ratings
if df["target"].isna().any():
    invalid = df.loc[
        df["target"].isna(), "MScore.2020"
    ].value_counts(dropna=False)

    raise ValueError(
        f"Missing or unrecognized credit ratings:\n{invalid}"
    )

df["target"] = df["target"].astype(int)

print("\nTARGET DISTRIBUTION:")
print(df["target"].value_counts())

print("\nTARGET PERCENTAGE:")
print(
    (df["target"].value_counts(normalize=True) * 100)
    .round(2)
)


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

# Check whether all required columns exist
missing_columns = [
    col for col in features + ["_source_sheet"]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT BY SOURCE SHEET
# --------------------------------------------------

test_sheet = "100k-121k"

train = df[df["_source_sheet"] != test_sheet].copy()
test = df[df["_source_sheet"] == test_sheet].copy()

if train.empty or test.empty:
    raise ValueError("Training or testing dataset is empty.")

X_train = train[features]
y_train = train["target"]

X_test = test[features]
y_test = test["target"]

print("\nTRAINING RECORDS:", len(X_train))
print("TEST RECORDS:", len(X_test))

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTEST TARGET DISTRIBUTION:")
print(y_test.value_counts())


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

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")


# --------------------------------------------------
# 7. MAKE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 8. MODEL EVALUATION
# --------------------------------------------------

print("\n" + "=" * 50)
print("SOURCE-SHEET VALIDATION RESULTS")
print("=" * 50)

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
    round(
        balanced_accuracy_score(y_test, predictions),
        4
    )
)

print(
    "ROC-AUC:",
    round(
        roc_auc_score(y_test, probabilities),
        4
    )
)

print(
    "PR-AUC:",
    round(
        average_precision_score(y_test, probabilities),
        4
    )
)


# --------------------------------------------------
# 9. SAVE EVALUATION RESULTS
# --------------------------------------------------

import os

os.makedirs("reports", exist_ok=True)

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions,
    "High_Risk_Probability": probabilities
})

results.to_csv(
    "reports/source_sheet_predictions.csv",
    index=False
)

print(
    "\nPredictions saved to "
    "reports/source_sheet_predictions.csv"
)


# --------------------------------------------------
# 10. FEATURE IMPORTANCE
# --------------------------------------------------

classifier = model.named_steps["classifier"]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": classifier.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))

importance.to_csv(
    "reports/source_sheet_feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully.")
