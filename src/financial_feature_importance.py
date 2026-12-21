
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/processed/modeling_dataset_2019_2020.csv")

X = df.drop(columns=[
    "MScore.2020.int",
    "MScore.2019.int"
])

y = df["MScore.2020.int"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

imputer = SimpleImputer(strategy="median")
X_train_imputed = imputer.fit_transform(X_train)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_imputed, y_train)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nFINANCIAL FEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    "reports/financial_feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 5))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Importance")
plt.title("Financial Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("reports/financial_feature_importance.png", dpi=300)
plt.show()
