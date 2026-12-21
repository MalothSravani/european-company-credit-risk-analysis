from pathlib import Path
import pandas as pd

EXCLUDED_SHEETS = {"Description", "Sheet8"}


def load_workbook(workbook_path: str | Path) -> pd.DataFrame:
    """Load and combine the company's data sheets without dropping records.

    The original workbook is split across multiple sheets. This function reads
    every data sheet, standardizes header whitespace, and concatenates rows.
    It deliberately does not impute or remove missing values at this stage.
    """
    workbook_path = Path(workbook_path)
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    excel_file = pd.ExcelFile(workbook_path)
    data_sheets = [
        sheet for sheet in excel_file.sheet_names
        if sheet not in EXCLUDED_SHEETS
    ]
    if not data_sheets:
        raise ValueError("No data sheets found. Check the workbook sheet names.")

    frames = []
    for sheet in data_sheets:
        frame = pd.read_excel(excel_file, sheet_name=sheet)
        frame.columns = frame.columns.astype(str).str.strip()
        frame["_source_sheet"] = sheet
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined.columns = combined.columns.astype(str).str.strip()

    required_columns = {"Company name", "Country", "MScore.2015", "MScore.2020"}
    missing_columns = required_columns.difference(combined.columns)
    if missing_columns:
        raise ValueError(
            "Workbook is missing expected columns: "
            + ", ".join(sorted(missing_columns))
        )

    return combined


def build_quality_reports(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return column-level missingness and dataset-level quality summaries."""
    missing = pd.DataFrame({
        "column": data.columns,
        "missing_count": data.isna().sum().values,
        "missing_percent": (data.isna().mean().values * 100).round(2),
        "dtype": data.dtypes.astype(str).values,
    }).sort_values("missing_percent", ascending=False)

    summary = pd.DataFrame([
        {"metric": "row_count", "value": len(data)},
        {"metric": "column_count", "value": data.shape[1]},
        {"metric": "duplicate_full_rows", "value": int(data.duplicated().sum())},
        {
            "metric": "duplicate_company_names",
            "value": int(data["Company name"].duplicated().sum()),
        },
        {"metric": "rows_with_any_missing_value", "value": int(data.isna().any(axis=1).sum())},
    ])
    return missing, summary
