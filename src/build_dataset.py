
import pandas as pd

from target import create_binary_target


# 1. Load only the required columns
feature_columns = [
    "MScore.2019",
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]

target_column = "MScore.2020"

df = pd.read_csv(
    "data/processed/credit_risk_combined.csv",
    usecols=feature_columns + [target_column]
)

print("Original dataset:", df.shape)


# 2. Create binary labels
df = create_binary_target(df, 2020)
df = create_binary_target(df, 2019)


# 3. Construct modelling dataset
model_columns = [
    "MScore.2019.int",
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019",
    "MScore.2020.int"
]

model_df = df[model_columns].copy()


# 4. Separate features and target
X = model_df.drop(columns=["MScore.2020.int"])
y = model_df["MScore.2020.int"]


# 5. Inspect data quality
print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nTarget distribution:")
print(y.value_counts(dropna=False))

print("\nTarget percentage:")
print(y.value_counts(normalize=True, dropna=False) * 100)


# 6. Save dataset without dropping or imputing records
model_df.to_csv(
    "data/processed/modeling_dataset_2019_2020.csv",
    index=False
)

print("\nModelling dataset saved successfully.")
