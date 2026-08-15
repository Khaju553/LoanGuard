import os

import joblib
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
)


# ============================================================
# 1. LOAD DATABASE CREDENTIALS
# ============================================================

load_dotenv()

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
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

query = "SELECT * FROM loan_features"

df = pd.read_sql(query, engine)

print("Dataset shape:", df.shape)


# ============================================================
# 3. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["default_flag"])

y = df["default_flag"].astype(int)


# ============================================================
# 4. SAME TRAIN / TEST SPLIT AS TRAIN_MODEL.PY
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Test rows:", len(X_test))


# ============================================================
# 5. LOAD BASELINE MODEL
# ============================================================

BASELINE_MODEL_PATH = (
    "model/xgb_loan_default_pipeline.pkl"
)

print("\nLoading baseline model...")

baseline_model = joblib.load(
    BASELINE_MODEL_PATH
)

print("Baseline model loaded.")


# ============================================================
# 6. LOAD TUNED MODEL
# ============================================================

TUNED_MODEL_PATH = (
    "model/xgb_loan_default_tuned_pipeline.pkl"
)

print("\nLoading tuned model...")

tuned_model = joblib.load(
    TUNED_MODEL_PATH
)

print("Tuned model loaded.")


# ============================================================
# 7. GENERATE PROBABILITIES
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

baseline_probability = (
    baseline_model.predict_proba(X_test)[:, 1]
)

tuned_probability = (
    tuned_model.predict_proba(X_test)[:, 1]
)

print("Predictions generated.")


# ============================================================
# 8. ROC-AUC COMPARISON
# ============================================================

baseline_roc_auc = roc_auc_score(
    y_test,
    baseline_probability,
)

tuned_roc_auc = roc_auc_score(
    y_test,
    tuned_probability,
)

baseline_average_precision = average_precision_score(
    y_test,
    baseline_probability,
)

tuned_average_precision = average_precision_score(
    y_test,
    tuned_probability,
)


# ============================================================
# 9. THRESHOLD ANALYSIS
# ============================================================

thresholds = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]


results = []


def evaluate_model(
    model_name,
    probabilities,
):

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0,
        )

        cm = confusion_matrix(
            y_test,
            predictions,
        )

        tn, fp, fn, tp = cm.ravel()

        results.append(
            {
                "model": model_name,
                "threshold": threshold,
                "roc_auc": (
                    baseline_roc_auc
                    if model_name == "baseline"
                    else tuned_roc_auc
                ),
                "average_precision": (
                    baseline_average_precision
                    if model_name == "baseline"
                    else tuned_average_precision
                ),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
                "true_negatives": tn,
            }
        )


# Evaluate both models

evaluate_model(
    "baseline",
    baseline_probability,
)

evaluate_model(
    "tuned",
    tuned_probability,
)


# ============================================================
# 10. CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# 11. DISPLAY BASELINE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL")
print("=" * 70)

baseline_results = results_df[
    results_df["model"] == "baseline"
]

print(
    baseline_results[
        [
            "threshold",
            "precision",
            "recall",
            "f1",
            "false_positives",
            "false_negatives",
        ]
    ].to_string(index=False)
)


# ============================================================
# 12. DISPLAY TUNED RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TUNED MODEL")
print("=" * 70)

tuned_results = results_df[
    results_df["model"] == "tuned"
]

print(
    tuned_results[
        [
            "threshold",
            "precision",
            "recall",
            "f1",
            "false_positives",
            "false_negatives",
        ]
    ].to_string(index=False)
)


# ============================================================
# 13. FIND BEST THRESHOLD FOR EACH MODEL
# ============================================================

best_baseline = baseline_results.loc[
    baseline_results["f1"].idxmax()
]

best_tuned = tuned_results.loc[
    tuned_results["f1"].idxmax()
]


# ============================================================
# 14. PRINT BEST RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BEST BASELINE CONFIGURATION")
print("=" * 70)

print(
    f"Threshold: {best_baseline['threshold']:.2f}"
)

print(
    f"Precision: {best_baseline['precision']:.4f}"
)

print(
    f"Recall: {best_baseline['recall']:.4f}"
)

print(
    f"F1: {best_baseline['f1']:.4f}"
)

print(
    f"False Positives: "
    f"{int(best_baseline['false_positives'])}"
)

print(
    f"False Negatives: "
    f"{int(best_baseline['false_negatives'])}"
)


print("\n" + "=" * 70)
print("BEST TUNED CONFIGURATION")
print("=" * 70)

print(
    f"Threshold: {best_tuned['threshold']:.2f}"
)

print(
    f"Precision: {best_tuned['precision']:.4f}"
)

print(
    f"Recall: {best_tuned['recall']:.4f}"
)

print(
    f"F1: {best_tuned['f1']:.4f}"
)

print(
    f"False Positives: "
    f"{int(best_tuned['false_positives'])}"
)

print(
    f"False Negatives: "
    f"{int(best_tuned['false_negatives'])}"
)


# ============================================================
# 15. MODEL-LEVEL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    f"Baseline ROC-AUC: "
    f"{baseline_roc_auc:.4f}"
)

print(
    f"Tuned ROC-AUC:    "
    f"{tuned_roc_auc:.4f}"
)

print(
    f"ROC-AUC improvement: "
    f"{tuned_roc_auc - baseline_roc_auc:+.4f}"
)

print()

print(
    f"Baseline Average Precision: "
    f"{baseline_average_precision:.4f}"
)

print(
    f"Tuned Average Precision:    "
    f"{tuned_average_precision:.4f}"
)

print(
    f"Average Precision improvement: "
    f"{tuned_average_precision - baseline_average_precision:+.4f}"
)

print()

print(
    f"Baseline Best F1: "
    f"{best_baseline['f1']:.4f}"
)

print(
    f"Tuned Best F1:    "
    f"{best_tuned['f1']:.4f}"
)

print(
    f"Best F1 improvement: "
    f"{best_tuned['f1'] - best_baseline['f1']:+.4f}"
)


# ============================================================
# 16. DETERMINE BEST MODEL
# ============================================================

if best_tuned["f1"] > best_baseline["f1"]:

    final_model = "tuned"
    final_threshold = best_tuned["threshold"]

else:

    final_model = "baseline"
    final_threshold = best_baseline["threshold"]


# ============================================================
# 17. FINAL RECOMMENDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL RECOMMENDATION")
print("=" * 70)

print(
    f"Recommended Model: "
    f"{final_model.upper()}"
)

print(
    f"Recommended Threshold: "
    f"{final_threshold:.2f}"
)

print()

if final_model == "tuned":

    print(
        "The tuned model provides the better "
        "F1 score at its optimal threshold."
    )

else:

    print(
        "The baseline model provides the better "
        "F1 score at its optimal threshold."
    )


# ============================================================
# 18. SAVE RESULTS
# ============================================================

OUTPUT_PATH = (
    "model/model_comparison.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETE")
print("=" * 70)
