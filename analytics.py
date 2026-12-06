"""Data transformations for the analytics dashboard."""
from collections import Counter
from datetime import datetime, timedelta
import pandas as pd


def violations_frame(records: list[dict]) -> pd.DataFrame:
    columns = [
        "id", "worker_id", "violation_type", "status", "confidence",
        "timestamp", "source_type", "session_id", "evidence_path",
    ]
    frame = pd.DataFrame(records, columns=columns)
    if not frame.empty:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
        frame["date"] = frame["timestamp"].dt.date
    return frame


def observations_frame(records: list[dict]) -> pd.DataFrame:
    columns = [
        "session_id", "worker_key", "worker_id", "status", "observed_at",
        "source_type", "started_at",
    ]
    frame = pd.DataFrame(records, columns=columns)
    if not frame.empty:
        frame["observed_at"] = pd.to_datetime(frame["observed_at"], errors="coerce", utc=True)
        frame["started_at"] = pd.to_datetime(frame["started_at"], errors="coerce", utc=True)
    return frame


def analytics_summary(violations: pd.DataFrame, observations: pd.DataFrame) -> dict:
    counts = violations["violation_type"].value_counts().to_dict() if not violations.empty else {}
    assessed = observations[observations["status"] != "Uncertain"] if not observations.empty else observations
    compliant = int((assessed["status"] == "Compliant").sum()) if not assessed.empty else 0
    rate = (100 * compliant / len(assessed)) if len(assessed) else None
    return {
        "violation_counts": counts,
        "assessed_workers": int(len(assessed)),
        "compliant_workers": compliant,
        "compliance_rate": rate,
    }


def violations_over_time(frame: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["date", "count"])
    recent = frame.dropna(subset=["timestamp"]).copy()
    if recent.empty:
        return pd.DataFrame(columns=["date", "count"])
    cutoff = pd.Timestamp.now(tz=recent["timestamp"].dt.tz).normalize() - pd.Timedelta(days=days - 1)
    recent = recent[recent["timestamp"] >= cutoff]
    if recent.empty:
        return pd.DataFrame(columns=["date", "count"])
    return (
        recent.assign(date=recent["timestamp"].dt.date)
        .groupby("date", as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
