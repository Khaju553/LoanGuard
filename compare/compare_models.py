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
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)

query = "SELECT * FROM loan_features"

df = pd.read_sql(query, engine)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["default_flag"])

y = df["default_flag"].astype(int)

print(f"Features: {X.shape[1]}")
print(f"Target rows: {len(y)}")


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")


# ============================================================
# 6. MODEL PATHS
# ============================================================

BASELINE_MODEL_PATH = (
    "model/xgb_loan_default_pipeline.pkl"
)

TUNED_MODEL_PATH = (
    "model/xgb_loan_default_tuned_pipeline.pkl"
)


# ============================================================
# 7. LOAD BASELINE MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BASELINE MODEL")
print("=" * 70)

if not os.path.exists(BASELINE_MODEL_PATH):
    raise FileNotFoundError(
        f"Baseline model not found: {BASELINE_MODEL_PATH}"
    )

baseline_model = joblib.load(
    BASELINE_MODEL_PATH
)

print("Baseline model loaded successfully.")


# ============================================================
# 8. LOAD TUNED MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING TUNED MODEL")
print("=" * 70)

if not os.path.exists(TUNED_MODEL_PATH):
    raise FileNotFoundError(
        f"Tuned model not found: {TUNED_MODEL_PATH}"
    )

tuned_model = joblib.load(
    TUNED_MODEL_PATH
)

print("Tuned model loaded successfully.")


# ============================================================
# 9. GENERATE PREDICTION PROBABILITIES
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

print("Baseline predictions generated.")
print("Tuned predictions generated.")


# ============================================================
# 10. ROC-AUC
# ============================================================

baseline_roc_auc = roc_auc_score(
    y_test,
    baseline_probability,
)

tuned_roc_auc = roc_auc_score(
    y_test,
    tuned_probability,
)


# ============================================================
# 11. AVERAGE PRECISION
# ============================================================

baseline_average_precision = (
    average_precision_score(
        y_test,
        baseline_probability,
    )
)

tuned_average_precision = (
    average_precision_score(
        y_test,
        tuned_probability,
    )
)


# ============================================================
# 12. THRESHOLDS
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


# ============================================================
# 13. EVALUATION FUNCTION
# ============================================================

results = []


def evaluate_model(
    model_name,
    probabilities,
    roc_auc,
    average_precision,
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
                "roc_auc": roc_auc,
                "average_precision": average_precision,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
                "true_negatives": tn,
            }
        )


# ============================================================
# 14. EVALUATE BASELINE MODEL
# ============================================================

evaluate_model(
    model_name="baseline",
    probabilities=baseline_probability,
    roc_auc=baseline_roc_auc,
    average_precision=baseline_average_precision,
)


# ============================================================
# 15. EVALUATE TUNED MODEL
# ============================================================

evaluate_model(
    model_name="tuned",
    probabilities=tuned_probability,
    roc_auc=tuned_roc_auc,
    average_precision=tuned_average_precision,
)


# ============================================================
# 16. CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# 17. DISPLAY BASELINE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL - THRESHOLD ANALYSIS")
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
# 18. DISPLAY TUNED RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TUNED MODEL - THRESHOLD ANALYSIS")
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
# 19. FIND BEST THRESHOLD
# ============================================================

best_baseline = baseline_results.loc[
    baseline_results["f1"].idxmax()
]

best_tuned = tuned_results.loc[
    tuned_results["f1"].idxmax()
]


# ============================================================
# 20. BEST BASELINE CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("BEST BASELINE CONFIGURATION")
print("=" * 70)

print(
    f"Threshold: "
    f"{best_baseline['threshold']:.2f}"
)

print(
    f"Precision: "
    f"{best_baseline['precision']:.4f}"
)

print(
    f"Recall: "
    f"{best_baseline['recall']:.4f}"
)

print(
    f"F1: "
    f"{best_baseline['f1']:.4f}"
)

print(
    f"False Positives: "
    f"{int(best_baseline['false_positives'])}"
)

print(
    f"False Negatives: "
    f"{int(best_baseline['false_negatives'])}"
)


# ============================================================
# 21. BEST TUNED CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("BEST TUNED CONFIGURATION")
print("=" * 70)

print(
    f"Threshold: "
    f"{best_tuned['threshold']:.2f}"
)

print(
    f"Precision: "
    f"{best_tuned['precision']:.4f}"
)

print(
    f"Recall: "
    f"{best_tuned['recall']:.4f}"
)

print(
    f"F1: "
    f"{best_tuned['f1']:.4f}"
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
# 22. MODEL-LEVEL COMPARISON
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
# 23. DETERMINE FINAL MODEL
# ============================================================

if best_tuned["f1"] > best_baseline["f1"]:

    final_model = "tuned"
    final_threshold = best_tuned["threshold"]

else:

    final_model = "baseline"
    final_threshold = best_baseline["threshold"]


# ============================================================
# 24. FINAL RECOMMENDATION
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
# 25. SAVE RESULTS
# ============================================================

os.makedirs(
    "model",
    exist_ok=True,
)

OUTPUT_PATH = (
    "model/model_comparison.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False,
)


# ============================================================
# 26. SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    [
        {
            "model": "baseline",
            "roc_auc": baseline_roc_auc,
            "average_precision": baseline_average_precision,
            "best_threshold": best_baseline["threshold"],
            "best_precision": best_baseline["precision"],
            "best_recall": best_baseline["recall"],
            "best_f1": best_baseline["f1"],
            "false_positives": best_baseline["false_positives"],
            "false_negatives": best_baseline["false_negatives"],
        },
        {
            "model": "tuned",
            "roc_auc": tuned_roc_auc,
            "average_precision": tuned_average_precision,
            "best_threshold": best_tuned["threshold"],
            "best_precision": best_tuned["precision"],
            "best_recall": best_tuned["recall"],
            "best_f1": best_tuned["f1"],
            "false_positives": best_tuned["false_positives"],
            "false_negatives": best_tuned["false_negatives"],
        },
    ]
)

SUMMARY_PATH = (
    "model/model_comparison_summary.csv"
)

summary_df.to_csv(
    SUMMARY_PATH,
    index=False,
)


# ============================================================
# 27. FINAL OUTPUT
# ============================================================

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nSummary saved to:")
print(SUMMARY_PATH)

print("\n" + "=" * 70)
print("MODEL COMPARISON COMPLETE")
print("=" * 70)