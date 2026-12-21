from pathlib import Path
import sys

# Make the project root importable when this file is run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_workbook, build_quality_reports

RAW_FILE = PROJECT_ROOT / "datasets" / "credit-risk.xlsx"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading workbook: {RAW_FILE}")
    data = load_workbook(RAW_FILE)

    # Save a combined staging dataset. No rows are removed and no values are
    # imputed here: this is intentional until we understand the missing data.
    combined_path = PROCESSED_DIR / "credit_risk_combined.csv"
    data.to_csv(combined_path, index=False)

    missing_report, summary_report = build_quality_reports(data)
    missing_path = REPORTS_DIR / "missing_values_report.csv"
    summary_path = REPORTS_DIR / "data_quality_summary.csv"
    missing_report.to_csv(missing_path, index=False)
    summary_report.to_csv(summary_path, index=False)

    print("\nData ingestion completed.")
    print(f"Combined dataset shape: {data.shape[0]:,} rows x {data.shape[1]} columns")
    print(f"Rows with at least one missing value: {int(data.isna().any(axis=1).sum()):,}")
    print(f"Duplicate full rows: {int(data.duplicated().sum()):,}")
    print(f"Combined CSV: {combined_path}")
    print(f"Missingness report: {missing_path}")
    print(f"Quality summary: {summary_path}")
    print("\nNo records were dropped and no missing values were filled.")


if __name__ == "__main__":
    main()
