import os

import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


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
# 3. LOAD PREDICTIONS WITH KNOWN ACTUAL OUTCOMES
# ============================================================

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
    WHERE actual_default IS NOT NULL
    ORDER BY created_at
    """
)


print("=" * 70)
print("PRODUCTION MODEL EVALUATION")
print("=" * 70)


try:

    df = pd.read_sql(
        query,
        engine,
    )

except Exception as error:

    print("\nERROR: Could not load prediction data.")
    print(error)

    raise SystemExit(1)


# ============================================================
# 4. CHECK WHETHER ACTUAL OUTCOMES EXIST
# ============================================================

print(
    f"\nPredictions with known actual outcomes: {len(df)}"
)


if df.empty:

    print("\nNo actual outcomes are available yet.")

    print(
        "\nThis is expected for newly created predictions."
    )

    print(
        "Keep actual_default as NULL until the real loan "
        "outcome becomes available."
    )

    raise SystemExit(0)


# ============================================================
# 5. PREPARE ACTUAL VALUES
# ============================================================

y_actual = (
    df["actual_default"]
    .astype(int)
)


# ============================================================
# 6. CREATE PREDICTIONS USING STORED THRESHOLD
# ============================================================

y_probability = (
    df["default_probability"]
)


y_pred = (
    y_probability
    >= df["threshold"]
).astype(int)


# ============================================================
# 7. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_actual,
    y_pred,
)


precision = precision_score(
    y_actual,
    y_pred,
    zero_division=0,
)


recall = recall_score(
    y_actual,
    y_pred,
    zero_division=0,
)


f1 = f1_score(
    y_actual,
    y_pred,
    zero_division=0,
)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_actual,
    y_pred,
    labels=[0, 1],
)


tn, fp, fn, tp = cm.ravel()


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PRODUCTION PERFORMANCE")
print("=" * 70)


print(
    f"Evaluated predictions: {len(df)}"
)

print(
    f"Accuracy:              {accuracy:.4f}"
)

print(
    f"Precision:             {precision:.4f}"
)

print(
    f"Recall:                {recall:.4f}"
)

print(
    f"F1 Score:              {f1:.4f}"
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


print(
    f"True Negatives:  {tn}"
)

print(
    f"False Positives: {fp}"
)

print(
    f"False Negatives: {fn}"
)

print(
    f"True Positives:  {tp}"
)


# ============================================================
# 10. MODEL VERSION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL VERSION")
print("=" * 70)


print(
    df["model_version"]
    .value_counts()
    .to_string()
)


# ============================================================
# 11. THRESHOLD SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD")
print("=" * 70)


print(
    df["threshold"]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# 12. SAVE PRODUCTION METRICS
# ============================================================

production_metrics = pd.DataFrame(
    [
        {
            "evaluated_predictions": len(df),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }
    ]
)


production_metrics.to_csv(
    "model/production_metrics.csv",
    index=False,
)


# ============================================================
# 13. SAVE INDIVIDUAL EVALUATION DATA
# ============================================================

evaluation_data = df.copy()


evaluation_data["predicted_default"] = y_pred


evaluation_data["correct_prediction"] = (
    evaluation_data["predicted_default"]
    ==
    evaluation_data["actual_default"]
)


evaluation_data.to_csv(
    "model/production_predictions_evaluated.csv",
    index=False,
)


# ============================================================
# 14. COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("PRODUCTION EVALUATION COMPLETE")
print("=" * 70)


print(
    "\nMetrics saved to:"
)

print(
    "model/production_metrics.csv"
)


print(
    "\nDetailed evaluation saved to:"
)

print(
    "model/production_predictions_evaluated.csv"
)
