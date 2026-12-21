
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = pd.read_csv("data/processed/modeling_dataset_2019_2020.csv")

X = df.drop(columns=["MScore.2020.int"])
y = df["MScore.2020.int"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

for threshold in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    predictions = (probabilities >= threshold).astype(int)

    print(f"\nTHRESHOLD: {threshold}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Precision:",
          round(precision_score(y_test, predictions), 3))
    print("Recall:",
          round(recall_score(y_test, predictions), 3))
    print("F1 Score:",
          round(f1_score(y_test, predictions), 3))
