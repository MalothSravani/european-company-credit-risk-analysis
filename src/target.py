
import pandas as pd

# Original credit rating classification
HIGH_RISK_RATINGS = {"CCC", "CC", "C", "D"}

def create_binary_target(df, year):
    column = f"MScore.{year}"

    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

    result = df.copy()

    result[f"MScore.{year}.int"] = (
        result[column]
        .map(lambda rating: 1 if rating in HIGH_RISK_RATINGS
             else 0 if pd.notna(rating)
             else pd.NA)
        .astype("Int64")
    )

    return result


if __name__ == "__main__":
    df = pd.read_csv(
        "data/processed/credit_risk_combined.csv",
        usecols=[
            f"MScore.{year}"
            for year in range(2015, 2021)
        ]
    )

    for year in range(2015, 2021):
        df = create_binary_target(df, year)

        target = df[f"MScore.{year}.int"]

        print(f"\nYear: {year}")
        print(target.value_counts(dropna=False))
