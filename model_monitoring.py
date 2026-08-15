import os

import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================

db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    database=os.getenv("DB_NAME"),
)

engine = create_engine(db_url)


# ============================================================
# 3. LOAD PREDICTION DATA
# ============================================================

query = text(
    """
    SELECT
        prediction_id,
        created_at,
        loan_amnt,
        default_probability,
        risk_level,
        decision,
        model_version,
        threshold
    FROM loan_predictions
    ORDER BY created_at ASC
    """
)


print("=" * 70)
print("MODEL MONITORING")
print("=" * 70)


try:

    df = pd.read_sql(
        query,
        engine,
    )

except Exception as error:

    print("\nERROR: Could not connect to PostgreSQL.")
    print(error)
    raise SystemExit(1)


# ============================================================
# 4. CHECK DATA
# ============================================================

print("\nPrediction records loaded:", len(df))


if df.empty:

    print("\nNo prediction records found.")

    raise SystemExit(0)


print("\nFirst records:")
print(
    df.head().to_string(
        index=False
    )
)


# ============================================================
# 5. BASIC MONITORING
# ============================================================

total_predictions = len(df)

average_probability = (
    df["default_probability"]
    .mean()
)

minimum_probability = (
    df["default_probability"]
    .min()
)

maximum_probability = (
    df["default_probability"]
    .max()
)


print("\n" + "=" * 70)
print("PREDICTION STATISTICS")
print("=" * 70)

print(
    f"Total predictions:       {total_predictions}"
)

print(
    f"Average probability:     {average_probability:.2%}"
)

print(
    f"Minimum probability:     {minimum_probability:.2%}"
)

print(
    f"Maximum probability:     {maximum_probability:.2%}"
)


# ============================================================
# 6. RISK DISTRIBUTION
# ============================================================

risk_distribution = (
    df["risk_level"]
    .value_counts()
    .reindex(
        ["LOW", "MEDIUM", "HIGH"],
        fill_value=0,
    )
)


print("\n" + "=" * 70)
print("RISK DISTRIBUTION")
print("=" * 70)

print(
    risk_distribution.to_string()
)


# ============================================================
# 7. RISK PERCENTAGES
# ============================================================

risk_percentages = (
    risk_distribution
    / total_predictions
    * 100
)


print("\nRisk percentages:")

for risk_level, percentage in risk_percentages.items():

    print(
        f"{risk_level:<10}: {percentage:.2f}%"
    )


# ============================================================
# 8. DECISION DISTRIBUTION
# ============================================================

decision_distribution = (
    df["decision"]
    .value_counts()
)


print("\n" + "=" * 70)
print("DECISION DISTRIBUTION")
print("=" * 70)

print(
    decision_distribution.to_string()
)


# ============================================================
# 9. MODEL VERSION MONITORING
# ============================================================

model_distribution = (
    df["model_version"]
    .value_counts()
)


print("\n" + "=" * 70)
print("MODEL VERSION DISTRIBUTION")
print("=" * 70)

print(
    model_distribution.to_string()
)


# ============================================================
# 10. THRESHOLD MONITORING
# ============================================================

threshold_distribution = (
    df["threshold"]
    .value_counts()
    .sort_index()
)


print("\n" + "=" * 70)
print("THRESHOLD DISTRIBUTION")
print("=" * 70)

print(
    threshold_distribution.to_string()
)


# ============================================================
# 11. DAILY PREDICTION VOLUME
# ============================================================

df["created_at"] = pd.to_datetime(
    df["created_at"]
)

df["prediction_date"] = (
    df["created_at"]
    .dt.date
)


daily_predictions = (
    df.groupby(
        "prediction_date"
    )
    .size()
)


print("\n" + "=" * 70)
print("DAILY PREDICTION VOLUME")
print("=" * 70)

print(
    daily_predictions.to_string()
)


# ============================================================
# 12. DAILY AVERAGE DEFAULT PROBABILITY
# ============================================================

daily_probability = (
    df.groupby(
        "prediction_date"
    )["default_probability"]
    .mean()
)


print("\n" + "=" * 70)
print("DAILY AVERAGE DEFAULT PROBABILITY")
print("=" * 70)

for date, probability in daily_probability.items():

    print(
        f"{date}: {probability:.2%}"
    )


# ============================================================
# 13. HIGH-RISK RATE
# ============================================================

high_risk_count = (
    df["risk_level"]
    .eq("HIGH")
    .sum()
)

high_risk_rate = (
    high_risk_count
    / total_predictions
)


print("\n" + "=" * 70)
print("HIGH-RISK MONITORING")
print("=" * 70)

print(
    f"High-risk predictions: {high_risk_count}"
)

print(
    f"High-risk rate:        {high_risk_rate:.2%}"
)


# ============================================================
# 14. PROBABILITY BANDS
# ============================================================

def probability_band(probability):

    if probability < 0.20:
        return "0-20%"

    elif probability < 0.40:
        return "20-40%"

    elif probability < 0.60:
        return "40-60%"

    elif probability < 0.80:
        return "60-80%"

    else:
        return "80-100%"


df["probability_band"] = (
    df["default_probability"]
    .apply(probability_band)
)


probability_distribution = (
    df["probability_band"]
    .value_counts()
    .reindex(
        [
            "0-20%",
            "20-40%",
            "40-60%",
            "60-80%",
            "80-100%",
        ],
        fill_value=0,
    )
)


print("\n" + "=" * 70)
print("DEFAULT PROBABILITY DISTRIBUTION")
print("=" * 70)

print(
    probability_distribution.to_string()
)


# ============================================================
# 15. MODEL HEALTH CHECK
# ============================================================

print("\n" + "=" * 70)
print("MODEL HEALTH CHECK")
print("=" * 70)


health_status = "HEALTHY"

warnings = []


# Check whether predictions exist

if total_predictions == 0:

    health_status = "WARNING"

    warnings.append(
        "No predictions available."
    )


# Check whether probability values are valid

invalid_probability_count = (
    (
        (df["default_probability"] < 0)
        |
        (df["default_probability"] > 1)
    )
    .sum()
)


if invalid_probability_count > 0:

    health_status = "WARNING"

    warnings.append(
        f"{invalid_probability_count} "
        "invalid probability values found."
    )


# Check whether threshold is consistent

unique_thresholds = (
    df["threshold"]
    .dropna()
    .unique()
)


if len(unique_thresholds) > 1:

    health_status = "WARNING"

    warnings.append(
        "Multiple decision thresholds detected."
    )


# Check whether model versions are consistent

unique_models = (
    df["model_version"]
    .dropna()
    .unique()
)


if len(unique_models) > 1:

    warnings.append(
        "Multiple model versions detected."
    )


print(
    f"Overall status: {health_status}"
)


if warnings:

    print("\nWarnings:")

    for warning in warnings:

        print(
            f"- {warning}"
        )

else:

    print(
        "No monitoring issues detected."
    )


# ============================================================
# 16. SAVE MONITORING SUMMARY
# ============================================================

summary = pd.DataFrame(
    [
        {
            "total_predictions": total_predictions,
            "average_probability": average_probability,
            "minimum_probability": minimum_probability,
            "maximum_probability": maximum_probability,
            "low_risk_count": risk_distribution["LOW"],
            "medium_risk_count": risk_distribution["MEDIUM"],
            "high_risk_count": risk_distribution["HIGH"],
            "high_risk_rate": high_risk_rate,
            "health_status": health_status,
        }
    ]
)


summary.to_csv(
    "model/monitoring_summary.csv",
    index=False,
)


# ============================================================
# 17. SAVE DAILY MONITORING
# ============================================================

daily_monitoring = pd.DataFrame(
    {
        "prediction_date": daily_predictions.index,
        "prediction_count": daily_predictions.values,
    }
)


daily_monitoring[
    "average_probability"
] = (
    daily_probability
    .reindex(
        daily_predictions.index
    )
    .values
)


daily_monitoring.to_csv(
    "model/daily_monitoring.csv",
    index=False,
)


# ============================================================
# 18. COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("MONITORING COMPLETE")
print("=" * 70)

print(
    "\nMonitoring summary saved to:"
)

print(
    "model/monitoring_summary.csv"
)

print(
    "\nDaily monitoring saved to:"
)

print(
    "model/daily_monitoring.csv"
)
