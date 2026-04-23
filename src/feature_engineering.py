"""Build per-student, per-outcome feature tables from activity logs.

This script aggregates login/attendance/activity events into fixed windows
before each grade outcome and into a rolling window between consecutive
assignments. Activity after the grade timestamp (or due timestamp fallback)
is excluded to prevent leakage. Events that occur after the outcome timestamp
are explicitly filtered and logged during validation.

Window definitions:
1. Fixed lookback windows (default: 7/14/30 days):
   * lookback_<N>d: [outcome_timestamp - N days, outcome_timestamp]
2. Between consecutive assignments:
   * since_prev_assignment: (previous_due_timestamp, outcome_timestamp]
     (falls back to previous outcome_timestamp when due timestamps are missing)

The outcome_timestamp is defined as grade_timestamp when available, otherwise
the due_timestamp. When both are missing, a fallback strategy can fill the
timestamp from event data.

Rules enforced:
* Use only events that occur on or before the outcome_timestamp.
* Fixed lookback windows are bounded by [outcome_timestamp - N days, outcome_timestamp].
* Events after outcome_timestamp are excluded and counted for validation logging.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd

LOGGER = logging.getLogger("feature_engineering")

DEFAULT_LOOKBACK_DAYS = [7, 14, 30]
COMMON_TIMESTAMP_COLUMNS = [
    "login_timestamp_utc",
    "event_timestamp",
    "timestamp",
    "activity_timestamp",
    "attendance_timestamp",
    "login_timestamp",
]


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def _resolve_timestamp_column(df: pd.DataFrame, preferred: Optional[str]) -> str:
    if preferred:
        if preferred not in df.columns:
            raise ValueError(f"Timestamp column '{preferred}' not found in {df.columns.tolist()}")
        return preferred
    for col in COMMON_TIMESTAMP_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError(
        "Unable to infer timestamp column. Provide --timestamp-col for the input table."
    )


def _ensure_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _prepare_event_table(
    df: pd.DataFrame,
    timestamp_col: Optional[str],
    table_label: str,
) -> pd.DataFrame:
    if "student_id" not in df.columns:
        raise ValueError(f"{table_label} data must include a 'student_id' column.")
    ts_col = _resolve_timestamp_column(df, timestamp_col)
    df = df.copy()
    # Normalize IDs to match outcomes (lowercase + trim) for anonymized IDs too.
    df["student_id"] = df["student_id"].astype(str).str.strip().str.lower()
    df["event_timestamp"] = _ensure_datetime(df[ts_col])
    df["event_date"] = df["event_timestamp"].dt.date
    return df


def _prepare_outcomes(
    df: pd.DataFrame,
    student_col: str,
    outcome_id_col: str,
    due_col: str,
    grade_ts_col: str,
) -> pd.DataFrame:
    missing = [col for col in [student_col, outcome_id_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Outcome data missing required columns: {missing}")
    df = df.copy()
    df.rename(columns={student_col: "student_id", outcome_id_col: "outcome_id"}, inplace=True)
    df["student_id"] = df["student_id"].astype(str).str.strip().str.lower()
    if due_col in df.columns:
        df["due_timestamp"] = _ensure_datetime(df[due_col])
    else:
        df["due_timestamp"] = pd.NaT
    if grade_ts_col in df.columns:
        df["grade_timestamp"] = _ensure_datetime(df[grade_ts_col])
    else:
        df["grade_timestamp"] = pd.NaT
    df["outcome_timestamp"] = df["grade_timestamp"].fillna(df["due_timestamp"])
    return df


def _fill_missing_outcome_timestamps(
    outcomes: pd.DataFrame,
    event_tables: Sequence[pd.DataFrame],
    strategy: str,
) -> pd.DataFrame:
    missing_mask = outcomes["outcome_timestamp"].isna()
    missing_count = int(missing_mask.sum())
    if missing_count == 0:
        return outcomes
    if strategy == "skip":
        LOGGER.warning(
            "Leaving %d outcomes without timestamps; windowed features may be empty.",
            missing_count,
        )
        return outcomes
    if not event_tables:
        LOGGER.warning(
            "No event tables provided; cannot fill %d missing outcome timestamps.",
            missing_count,
        )
        return outcomes

    if strategy == "global_last_event":
        last_event = pd.NaT
        for events in event_tables:
            if "event_timestamp" not in events.columns:
                continue
            candidate = events["event_timestamp"].max()
            if pd.isna(last_event) or (pd.notna(candidate) and candidate > last_event):
                last_event = candidate
        if pd.isna(last_event):
            LOGGER.warning(
                "Event tables have no timestamps; cannot fill %d missing outcome timestamps.",
                missing_count,
            )
            return outcomes
        outcomes.loc[missing_mask, "outcome_timestamp"] = last_event
        LOGGER.info(
            "Filled %d missing outcome timestamps with global last event timestamp %s.",
            missing_count,
            last_event,
        )
        return outcomes

    series_list = []
    for events in event_tables:
        if "event_timestamp" not in events.columns:
            continue
        series = (
            events.dropna(subset=["event_timestamp"])
            .groupby("student_id")["event_timestamp"]
            .max()
        )
        if not series.empty:
            series_list.append(series)
    if not series_list:
        LOGGER.warning(
            "Event tables have no timestamps; cannot fill %d missing outcome timestamps.",
            missing_count,
        )
        return outcomes

    last_by_student = pd.concat(series_list, axis=1).max(axis=1)
    filled = outcomes.loc[missing_mask, "student_id"].map(last_by_student)
    fill_count = int(filled.notna().sum())
    outcomes.loc[missing_mask, "outcome_timestamp"] = filled
    LOGGER.info(
        "Filled %d/%d missing outcome timestamps using per-student last event time.",
        fill_count,
        missing_count,
    )
    return outcomes


def _add_window_columns(outcomes: pd.DataFrame, lookback_days: Iterable[int]) -> dict[str, tuple[str, str]]:
    windows: dict[str, tuple[str, str]] = {}
    for days in lookback_days:
        label = f"lookback_{days}d"
        start_col = f"{label}_start"
        end_col = f"{label}_end"
        outcomes[start_col] = outcomes["outcome_timestamp"] - pd.Timedelta(days=days)
        outcomes[end_col] = outcomes["outcome_timestamp"]
        windows[label] = (start_col, end_col)

    boundary_timestamp = outcomes["due_timestamp"].fillna(outcomes["outcome_timestamp"])
    sorted_outcomes = outcomes.assign(_sort_key=boundary_timestamp).sort_values(
        ["student_id", "_sort_key"]
    )
    prev_boundary = sorted_outcomes.groupby("student_id")["_sort_key"].shift(1)
    outcomes["prev_due_timestamp"] = pd.Series(
        pd.NaT, index=outcomes.index, dtype="datetime64[ns, UTC]"
    )
    outcomes.loc[sorted_outcomes.index, "prev_due_timestamp"] = prev_boundary.astype(
        "datetime64[ns, UTC]"
    )
    outcomes["since_prev_assignment_start"] = outcomes["prev_due_timestamp"]
    outcomes["since_prev_assignment_end"] = outcomes["outcome_timestamp"]
    windows["since_prev_assignment"] = (
        "since_prev_assignment_start",
        "since_prev_assignment_end",
    )
    return windows


def _aggregate_events(
    outcomes: pd.DataFrame,
    events: pd.DataFrame,
    windows: dict[str, tuple[str, str]],
    prefix: str,
) -> pd.DataFrame:
    outcomes_base = outcomes[["outcome_id", "student_id"]].drop_duplicates()
    activity_col = "activity" if "activity" in events.columns else None
    outcome_students = outcomes["student_id"].dropna().unique()
    event_match_rate = (
        events["student_id"].isin(outcome_students).mean() if len(events) else 0.0
    )
    ts_rate = events["event_timestamp"].notna().mean() if len(events) else 0.0
    LOGGER.info(
        "%s coverage: events=%d, student_id match=%.1f%%, timestamp non-null=%.1f%%.",
        prefix,
        len(events),
        event_match_rate * 100,
        ts_rate * 100,
    )

    # Avoid column collision if events has outcome_id
    if "outcome_id" in events.columns:
        events = events.drop(columns=["outcome_id"])

    for label, (start_col, end_col) in windows.items():
        merged = outcomes[["outcome_id", "student_id", start_col, end_col]].merge(
            events, on="student_id", how="left"
        )
        post_outcome_mask = (
            merged[end_col].notna()
            & merged["event_timestamp"].notna()
            & (merged["event_timestamp"] > merged[end_col])
        )
        if post_outcome_mask.any():
            LOGGER.warning(
                "Excluded %d %s events occurring after outcome timestamps for window '%s'.",
                int(post_outcome_mask.sum()),
                prefix,
                label,
            )
        mask = (
            merged[start_col].notna()
            & merged[end_col].notna()
            & merged["event_timestamp"].notna()
            & (merged["event_timestamp"] > merged[start_col])
            & (merged["event_timestamp"] <= merged[end_col])
        )
        scoped = merged.loc[mask]

        agg = scoped.groupby(["outcome_id", "student_id"]).agg(
            event_count=("event_timestamp", "count"),
            active_days=("event_date", "nunique"),
        )
        if activity_col:
            agg["unique_activities"] = scoped.groupby(["outcome_id", "student_id"])[
                activity_col
            ].nunique()
        agg = agg.reset_index()

        agg.rename(
            columns={
                "event_count": f"{prefix}_{label}_event_count",
                "active_days": f"{prefix}_{label}_active_days",
                "unique_activities": f"{prefix}_{label}_unique_activities",
            },
            inplace=True,
        )

        outcomes_base = outcomes_base.merge(agg, on=["outcome_id", "student_id"], how="left")

    for col in outcomes_base.columns:
        if col.endswith("_event_count") or col.endswith("_active_days") or col.endswith(
            "_unique_activities"
        ):
            outcomes_base[col] = outcomes_base[col].fillna(0).astype(int)

    for label in windows:
        event_col = f"{prefix}_{label}_event_count"
        if event_col in outcomes_base.columns:
            coverage = (outcomes_base[event_col] > 0).mean() * 100
            LOGGER.info(
                "%s coverage: %s with any events = %.1f%%.",
                prefix,
                label,
                coverage,
            )

    return outcomes_base


def _write_outputs(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix:
        if output_path.suffix.lower() == ".csv":
            df.to_csv(output_path, index=False)
            return
        if output_path.suffix.lower() == ".parquet":
            df.to_parquet(output_path, index=False)
            return
        raise ValueError("Output path must be .csv or .parquet, or omit suffix for both.")
    df.to_parquet(output_path.with_suffix(".parquet"), index=False)
    df.to_csv(output_path.with_suffix(".csv"), index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-student outcome features from activity logs.",
    )
    parser.add_argument("--grade-path", type=Path, required=True, help="CSV/Parquet of outcomes.")
    parser.add_argument("--login-path", type=Path, default=None, help="CSV/Parquet of login events.")
    parser.add_argument(
        "--attendance-path", type=Path, default=None, help="CSV/Parquet of attendance events."
    )
    parser.add_argument(
        "--activity-path", type=Path, default=None, help="CSV/Parquet of activity events."
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        nargs="*",
        default=DEFAULT_LOOKBACK_DAYS,
        help="Fixed lookback windows (in days) before the outcome timestamp.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("dataset-analysis/feature_table"),
        help="Output base path (.csv/.parquet optional).",
    )
    parser.add_argument("--grade-student-col", default="student_id")
    parser.add_argument("--grade-outcome-id-col", default="outcome_id")
    parser.add_argument("--grade-due-col", default="due_timestamp")
    parser.add_argument("--grade-grade-timestamp-col", default="grade_timestamp")
    parser.add_argument("--logins-timestamp-col", default=None)
    parser.add_argument("--attendance-timestamp-col", default=None)
    parser.add_argument("--activity-timestamp-col", default=None)
    parser.add_argument(
        "--missing-outcome-strategy",
        choices=["skip", "student_last_event", "global_last_event"],
        default="student_last_event",
        help="How to fill missing outcome timestamps when grades lack dates.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    grades = _load_table(args.grade_path)
    outcomes = _prepare_outcomes(
        grades,
        student_col=args.grade_student_col,
        outcome_id_col=args.grade_outcome_id_col,
        due_col=args.grade_due_col,
        grade_ts_col=args.grade_grade_timestamp_col,
    )

    event_tables: list[tuple[str, pd.DataFrame]] = []
    if args.login_path:
        login_events = _prepare_event_table(
            _load_table(args.login_path), args.logins_timestamp_col, "login"
        )
        event_tables.append(("login", login_events))
    if args.attendance_path:
        attendance_events = _prepare_event_table(
            _load_table(args.attendance_path), args.attendance_timestamp_col, "attendance"
        )
        event_tables.append(("attendance", attendance_events))
    if args.activity_path:
        activity_events = _prepare_event_table(
            _load_table(args.activity_path), args.activity_timestamp_col, "activity"
        )
        event_tables.append(("activity", activity_events))

    outcomes = _fill_missing_outcome_timestamps(
        outcomes,
        [table for _, table in event_tables],
        args.missing_outcome_strategy,
    )
    windows = _add_window_columns(outcomes, args.lookback_days)

    feature_frames = []
    for label, events in event_tables:
        feature_frames.append(_aggregate_events(outcomes, events, windows, label))

    feature_table = outcomes.copy()
    for frame in feature_frames:
        feature_table = feature_table.merge(frame, on=["outcome_id", "student_id"], how="left")

    _write_outputs(feature_table, args.output_path)
    LOGGER.info("Wrote feature table to %s", args.output_path)


if __name__ == "__main__":
    main()
