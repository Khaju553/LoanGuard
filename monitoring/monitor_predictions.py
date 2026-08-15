import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "model"

DAILY_MONITORING_PATH = MODEL_DIR / "daily_monitoring.csv"
MONITORING_SUMMARY_PATH = MODEL_DIR / "monitoring_summary.csv"


# ============================================================
# LOAD DATABASE CONFIGURATION
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")


db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    database=os.getenv("DB_NAME"),
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

engine = create_engine(db_url)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

print("=" * 70)
print("LOAN DEFAULT MODEL MONITORING")
print("=" * 70)

query = text(
    """
    SELECT
        prediction_id,
        created_at,
        default_probability,
        risk_level,
        decision,
        model_version,
        threshold,
        actual_default
    FROM loan_predictions
    ORDER BY created_at
    """
)


with engine.connect() as connection:
    df = pd.read_sql(query, connection)


# ============================================================
# CHECK DATA
# ============================================================

if df.empty:

    print("\nNo prediction records found.")

    empty_summary = pd.DataFrame(
        [
            {
                "total_predictions": 0,
                "average_probability": 0.0,
                "minimum_probability": 0.0,
                "maximum_probability": 0.0,
                "low_risk_count": 0,
                "medium_risk_count": 0,
                "high_risk_count": 0,
                "high_risk_rate": 0.0,
                "health_status": "NO_DATA",
            }
        ]
    )

    empty_summary.to_csv(
        MONITORING_SUMMARY_PATH,
        index=False,
    )

    print(
        f"\nMonitoring summary saved to:\n"
        f"{MONITORING_SUMMARY_PATH}"
    )

    raise SystemExit(0)


# ============================================================
# CLEAN DATA
# ============================================================

df["created_at"] = pd.to_datetime(
    df["created_at"],
    errors="coerce",
)

df["default_probability"] = pd.to_numeric(
    df["default_probability"],
    errors="coerce",
)

df = df.dropna(
    subset=[
        "created_at",
        "default_probability",
    ]
).copy()


# ============================================================
# BASIC MONITORING METRICS
# ============================================================

total_predictions = len(df)

average_probability = df[
    "default_probability"
].mean()

minimum_probability = df[
    "default_probability"
].min()

maximum_probability = df[
    "default_probability"
].max()


# ============================================================
# RISK DISTRIBUTION
# ============================================================

low_risk_count = (
    df["risk_level"]
    .astype(str)
    .str.lower()
    .eq("low")
    .sum()
)

medium_risk_count = (
    df["risk_level"]
    .astype(str)
    .str.lower()
    .eq("medium")
    .sum()
)

high_risk_count = (
    df["risk_level"]
    .astype(str)
    .str.lower()
    .eq("high")
    .sum()
)


high_risk_rate = (
    high_risk_count / total_predictions
    if total_predictions > 0
    else 0.0
)


# ============================================================
# MONITORING HEALTH
# ============================================================

# This is an operational monitoring indicator.
#
# It does NOT mean that the model is statistically validated.
# It simply checks whether the current prediction volume
# and probabilities are available and usable.

if total_predictions == 0:

    health_status = "NO_DATA"

elif (
    average_probability >= 0
    and average_probability <= 1
    and minimum_probability >= 0
    and maximum_probability <= 1
):

    health_status = "HEALTHY"

else:

    health_status = "CHECK_DATA"


# ============================================================
# PRINT MONITORING SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MONITORING SUMMARY")
print("=" * 70)

print(
    f"Total predictions:       {total_predictions}"
)

print(
    f"Average probability:     {average_probability:.4f}"
)

print(
    f"Minimum probability:     {minimum_probability:.4f}"
)

print(
    f"Maximum probability:     {maximum_probability:.4f}"
)

print(
    f"Low-risk predictions:    {low_risk_count}"
)

print(
    f"Medium-risk predictions: {medium_risk_count}"
)

print(
    f"High-risk predictions:   {high_risk_count}"
)

print(
    f"High-risk rate:          {high_risk_rate:.2%}"
)

print(
    f"Health status:            {health_status}"
)


# ============================================================
# DAILY MONITORING
# ============================================================

df["prediction_date"] = (
    df["created_at"]
    .dt.date
    .astype(str)
)


daily_monitoring = (
    df.groupby("prediction_date")
    .agg(
        prediction_count=(
            "prediction_id",
            "count",
        ),
        average_probability=(
            "default_probability",
            "mean",
        ),
    )
    .reset_index()
)


# ============================================================
# SAVE DAILY MONITORING
# ============================================================

daily_monitoring.to_csv(
    DAILY_MONITORING_PATH,
    index=False,
)


# ============================================================
# CREATE SUMMARY DATAFRAME
# ============================================================

monitoring_summary = pd.DataFrame(
    [
        {
            "total_predictions": total_predictions,
            "average_probability": average_probability,
            "minimum_probability": minimum_probability,
            "maximum_probability": maximum_probability,
            "low_risk_count": low_risk_count,
            "medium_risk_count": medium_risk_count,
            "high_risk_count": high_risk_count,
            "high_risk_rate": high_risk_rate,
            "health_status": health_status,
        }
    ]
)


# ============================================================
# SAVE MONITORING SUMMARY
# ============================================================

monitoring_summary.to_csv(
    MONITORING_SUMMARY_PATH,
    index=False,
)


# ============================================================
# LABELED PREDICTIONS
# ============================================================

labeled_predictions = df[
    df["actual_default"].notna()
].copy()


print("\n" + "=" * 70)
print("ACTUAL OUTCOME STATUS")
print("=" * 70)

print(
    f"Total predictions: {total_predictions}"
)

print(
    f"Labeled predictions: {len(labeled_predictions)}"
)

print(
    f"Unlabeled predictions: "
    f"{total_predictions - len(labeled_predictions)}"
)


# ============================================================
# OPTIONAL PERFORMANCE MONITORING
# ============================================================

if len(labeled_predictions) > 0:

    print("\nActual outcomes are available.")

    actual_default_distribution = (
        labeled_predictions[
            "actual_default"
        ]
        .value_counts()
        .sort_index()
    )

    print("\nActual default distribution:")

    print(
        actual_default_distribution.to_string()
    )

else:

    print(
        "\nNo actual default outcomes are available yet."
    )

    print(
        "Prediction performance cannot be calculated "
        "from the current records."
    )


# ============================================================
# SAVE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FILES GENERATED")
print("=" * 70)

print(
    f"Daily monitoring:\n"
    f"{DAILY_MONITORING_PATH}"
)

print(
    f"\nMonitoring summary:\n"
    f"{MONITORING_SUMMARY_PATH}"
)

print("\n" + "=" * 70)
print("MONITORING COMPLETE")
print("=" * 70)