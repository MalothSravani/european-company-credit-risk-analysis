
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = pd.read_csv(
    "reports/source_sheet_predictions.csv"
)

y_true = df["Actual"]
probabilities = df["High_Risk_Probability"]

print("HELD-OUT SOURCE SHEET THRESHOLD ANALYSIS")

for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print(f"\nTHRESHOLD: {threshold}")

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print(
        "Precision:",
        round(precision_score(y_true, predictions), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_true, predictions), 4)
    )

    print(
        "F1 Score:",
        round(f1_score(y_true, predictions), 4)
    )
