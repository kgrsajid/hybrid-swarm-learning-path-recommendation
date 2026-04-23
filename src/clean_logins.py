"""Utility to clean login/activity Excel files.

The script scans Excel files in a data directory, detects sheets containing
login/activity information based on column names, standardizes timestamp and
identifier fields, and exports cleaned tables plus a processing summary.
"""

import sys

try:
    import pandas as pd
except ImportError as exc:
    print(
        "pandas is required; please install with '" f"{sys.executable} -m pip install pandas' "
        "for the Python interpreter running this script.\n"
        f"ImportError details: {exc}"
    )
    sys.exit(1)


import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Patterns for detecting relevant columns
LOGIN_PATTERNS = ["login", "sign in", "access", "entered"]
TIMESTAMP_PATTERNS = ["timestamp", "time", "date", "created_at", "created at"]
ACTIVITY_PATTERNS = ["activity", "page view", "pageview", "action", "event", "page"]
IDENTIFIER_PATTERNS = ["student", "user", "id", "username", "email"]

# Default term start dates (ISO format)
DEFAULT_TERM_START_DATES = {
    "2023_fall": "2023-08-28",
    "2024_spring": "2024-01-22",
    "2024_fall": "2024-08-26",
}

LOGGER = logging.getLogger("clean_logins")


def normalize_column_name(name: str) -> str:
    return name.strip().lower().replace("\n", " ")


def load_term_start_dates(config_path: Optional[Path]) -> Dict[str, pd.Timestamp]:
    """Load term start dates from JSON or fall back to defaults."""
    if config_path is None:
        source = DEFAULT_TERM_START_DATES
    else:
        with config_path.open("r", encoding="utf-8") as fp:
            source = json.load(fp)
    return {key: pd.to_datetime(val).tz_localize("UTC") for key, val in source.items()}


def find_column(columns: Iterable[str], patterns: List[str]) -> Optional[str]:
    for col in columns:
        lower_col = col.lower()
        if any(pattern in lower_col for pattern in patterns):
            return col
    return None


def identify_relevant_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    columns = df.columns
    timestamp_col = find_column(columns, TIMESTAMP_PATTERNS + LOGIN_PATTERNS)
    activity_col = find_column(columns, ACTIVITY_PATTERNS)
    identifier_col = find_column(columns, IDENTIFIER_PATTERNS)
    return identifier_col, timestamp_col, activity_col


def is_login_sheet(df: pd.DataFrame) -> bool:
    identifier_col, timestamp_col, activity_col = identify_relevant_columns(df)
    return timestamp_col is not None and (identifier_col is not None or activity_col is not None)


def coerce_timestamp(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    # pandas will convert tz-aware to UTC automatically when utc=True
    return parsed


def normalize_identifier(series: pd.Series) -> pd.Series:
    if series.dtype == object:
        return series.astype(str).str.strip().str.lower().replace({"nan": pd.NA})
    return series


def derive_week_of_term(timestamps: pd.Series, term_starts: Dict[str, pd.Timestamp]) -> pd.Series:
    if not term_starts:
        return pd.Series(pd.NA, index=timestamps.index)

    starts = sorted(term_starts.items(), key=lambda item: item[1])

    def find_week(ts: pd.Timestamp) -> Optional[int]:
        if pd.isna(ts):
            return pd.NA
        ts_utc = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
        for _, start in reversed(starts):
            if ts_utc >= start:
                delta = ts_utc - start
                return int(delta.days // 7 + 1)
        return pd.NA

    return timestamps.apply(find_week)


def clean_login_dataframe(df: pd.DataFrame, term_starts: Dict[str, pd.Timestamp]) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]

    identifier_col, timestamp_col, activity_col = identify_relevant_columns(df)
    if timestamp_col is None:
        return pd.DataFrame()

    if identifier_col and identifier_col != "student_id":
        df.rename(columns={identifier_col: "student_id"}, inplace=True)
    if activity_col and activity_col != "activity":
        df.rename(columns={activity_col: "activity"}, inplace=True)
    if timestamp_col and timestamp_col != "login_timestamp":
        df.rename(columns={timestamp_col: "login_timestamp"}, inplace=True)

    if "student_id" in df:
        df["student_id"] = normalize_identifier(df["student_id"])
    if "activity" in df:
        df["activity"] = df["activity"].astype(str).str.strip().str.lower().replace({"nan": pd.NA})

    df["login_timestamp_utc"] = coerce_timestamp(df.get("login_timestamp"))
    df["login_date"] = df["login_timestamp_utc"].dt.date
    df["week_of_term"] = derive_week_of_term(df["login_timestamp_utc"], term_starts)

    # Define strict critical fields
    required_fields = ["student_id", "login_timestamp_utc"]
    
    # If a required column is missing entirely, all rows are critical-missing
    missing_cols = [col for col in required_fields if col not in df.columns]
    if missing_cols:
        df["missing_critical_fields"] = True
    else:
        df["missing_critical_fields"] = df[required_fields].isna().any(axis=1)

    before_dedup = len(df)
    df.drop_duplicates(
        subset=[col for col in ["student_id", "login_timestamp_utc", "activity"] if col in df.columns],
        inplace=True,
    )
    LOGGER.debug("Dropped %s duplicates", before_dedup - len(df))

    return df


def export_outputs(df: pd.DataFrame, base_output: Path) -> None:
    base_output.parent.mkdir(parents=True, exist_ok=True)
    
    # Split into valid and invalid
    if "missing_critical_fields" in df.columns:
        invalid_mask = df["missing_critical_fields"]
        valid_df = df[~invalid_mask].copy()
        invalid_df = df[invalid_mask].copy()
    else:
        valid_df = df.copy()
        invalid_df = pd.DataFrame()

    # Export Valid
    try:
        valid_df.to_parquet(base_output.with_suffix(".parquet"), index=False)
    except ImportError:
        pass
    valid_df.to_csv(base_output.with_suffix(".csv"), index=False)

    # Export Invalid (if any)
    if not invalid_df.empty:
        invalid_output = base_output.parent / f"{base_output.name}__invalid_rows"
        try:
            invalid_df.to_parquet(invalid_output.with_suffix(".parquet"), index=False)
        except ImportError:
            pass
        invalid_df.to_csv(invalid_output.with_suffix(".csv"), index=False)


def process_file(path: Path, output_dir: Path, term_starts: Dict[str, pd.Timestamp], summary: List[dict]) -> None:
    LOGGER.info("Processing %s", path.name)
    xls = pd.ExcelFile(path)
    for sheet_name in xls.sheet_names:
        df = xls.parse(sheet_name)
        if not is_login_sheet(df):
            LOGGER.info("Skipping sheet %s in %s - no login patterns detected", sheet_name, path.name)
            continue
        cleaned = clean_login_dataframe(df, term_starts)
        if cleaned.empty:
            LOGGER.warning("Sheet %s in %s produced no rows after cleaning", sheet_name, path.name)
            continue

        base_output = output_dir / f"{path.stem}__{sheet_name.replace(' ', '_')}"
        export_outputs(cleaned, base_output)

        summary.append(
            {
                "file": path.name,
                "sheet": sheet_name,
                "rows_raw": len(df),
                "rows_cleaned": len(cleaned),
                "rows_valid": int((~cleaned["missing_critical_fields"]).sum()) if "missing_critical_fields" in cleaned else len(cleaned),
                "rows_missing_critical": int(cleaned["missing_critical_fields"].sum())
                if "missing_critical_fields" in cleaned
                else 0,
                "rows_deduplicated": len(df) - len(cleaned),
            }
        )


def write_summary(summary: List[dict], output_dir: Path) -> None:
    if not summary:
        return
    summary_df = pd.DataFrame(summary)
    summary_path = output_dir / "processing_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    summary_df.to_parquet(output_dir / "processing_summary.parquet", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean login/activity data from Excel files in data directory."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing Excel files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset-analysis/processed"),
        help="Directory for cleaned outputs.",
    )
    parser.add_argument(
        "--term-start-dates",
        type=Path,
        default=None,
        help="Optional path to JSON file with term start dates.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    term_starts = load_term_start_dates(args.term_start_dates)
    summary: List[dict] = []

    for excel_path in sorted(args.data_dir.glob("*.xlsx")):
        process_file(excel_path, args.output_dir, term_starts, summary)

    if not summary:
        LOGGER.warning(
            "No login sheets were detected in %s; no cleaned files were written.",
            args.data_dir,
        )
    else:
        write_summary(summary, args.output_dir)
        LOGGER.info("Wrote cleaned outputs and summary to %s", args.output_dir)


if __name__ == "__main__":
    main()
