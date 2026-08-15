import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "model/xgb_loan_default_pipeline.pkl"

VALIDATION_METRICS_PATH = "model/validation_metrics.csv"
THRESHOLD_RESULTS_PATH = "model/threshold_analysis.csv"
CONFUSION_MATRIX_PATH = "model/confusion_matrix.png"
ROC_CURVE_PATH = "model/roc_curve.png"
PR_CURVE_PATH = "model/precision_recall_curve.png"


# ============================================================
# 2. LOAD DATABASE CREDENTIALS
# ============================================================

print("=" * 60)
print("MODEL VALIDATION")
print("=" * 60)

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
# 3. LOAD DATA FROM POSTGRESQL
# ============================================================

print("\nLoading data from PostgreSQL...")

query = "SELECT * FROM loan_features"

df = pd.read_sql(query, engine)

print("Dataset shape:", df.shape)


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(columns=["default_flag"])

y = df["default_flag"].astype(int)

print("Features:", X.shape)
print("Target:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


# ============================================================
# 5. RECREATE SAME TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# 6. LOAD SAVED MODEL
# ============================================================

print("\nLoading saved model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 7. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_probability = pipeline.predict_proba(X_test)[:, 1]

# Default project threshold
threshold = 0.50

y_pred = (
    y_probability >= threshold
).astype(int)


# ============================================================
# 8. MODEL PERFORMANCE
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    y_probability,
)

accuracy = accuracy_score(
    y_test,
    y_pred,
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0,
)

average_precision = average_precision_score(
    y_test,
    y_probability,
)


print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"ROC-AUC:           {roc_auc:.4f}")
print(f"Accuracy:           {accuracy:.4f}")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1 Score:           {f1:.4f}")
print(f"Average Precision:  {average_precision:.4f}")


# ============================================================
# 9. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0,
    )
)


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)

print("\nTrue Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)


# ============================================================
# 11. SAVE VALIDATION METRICS
# ============================================================

metrics_df = pd.DataFrame(
    [
        {
            "roc_auc": roc_auc,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "average_precision": average_precision,
            "threshold": threshold,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }
    ]
)

metrics_df.to_csv(
    VALIDATION_METRICS_PATH,
    index=False,
)

print(
    f"\nSaved metrics to: {VALIDATION_METRICS_PATH}"
)


# ============================================================
# 12. THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("THRESHOLD ANALYSIS")
print("=" * 60)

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

threshold_results = []

for current_threshold in thresholds:

    predictions = (
        y_probability >= current_threshold
    ).astype(int)

    current_precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    current_recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    current_f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    current_cm = confusion_matrix(
        y_test,
        predictions,
    )

    current_tn, current_fp, current_fn, current_tp = (
        current_cm.ravel()
    )

    threshold_results.append(
        {
            "threshold": current_threshold,
            "precision": current_precision,
            "recall": current_recall,
            "f1": current_f1,
            "false_positives": current_fp,
            "false_negatives": current_fn,
            "true_positives": current_tp,
            "true_negatives": current_tn,
        }
    )


threshold_df = pd.DataFrame(
    threshold_results
)

print(
    threshold_df.to_string(
        index=False
    )
)


# ============================================================
# 13. FIND BEST F1 THRESHOLD
# ============================================================

best_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

best_threshold = best_row["threshold"]
best_f1 = best_row["f1"]

print("\n" + "=" * 60)
print("BEST F1 THRESHOLD")
print("=" * 60)

print(f"Best Threshold: {best_threshold:.2f}")
print(f"Best F1 Score:  {best_f1:.4f}")


threshold_df.to_csv(
    THRESHOLD_RESULTS_PATH,
    index=False,
)

print(
    f"\nSaved threshold analysis to: "
    f"{THRESHOLD_RESULTS_PATH}"
)


# ============================================================
# 14. ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    y_probability,
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    ROC_CURVE_PATH,
    dpi=150,
)

plt.close()

print(
    f"Saved ROC curve to: {ROC_CURVE_PATH}"
)


# ============================================================
# 15. PRECISION-RECALL CURVE
# ============================================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test,
        y_probability,
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"AP = {average_precision:.4f}",
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")

plt.legend()

plt.tight_layout()

plt.savefig(
    PR_CURVE_PATH,
    dpi=150,
)

plt.close()

print(
    f"Saved Precision-Recall curve to: "
    f"{PR_CURVE_PATH}"
)


# ============================================================
# 16. CONFUSION MATRIX VISUALIZATION
# ============================================================

plt.figure(figsize=(7, 6))

plt.imshow(
    cm,
    interpolation="nearest",
)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xticks(
    [0, 1],
    ["No Default", "Default"],
)

plt.yticks(
    [0, 1],
    ["No Default", "Default"],
)

plt.xlabel("Predicted")
plt.ylabel("Actual")


for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
        )


plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=150,
)

plt.close()

print(
    f"Saved confusion matrix to: "
    f"{CONFUSION_MATRIX_PATH}"
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION COMPLETE")
print("=" * 60)

print(f"ROC-AUC:          {roc_auc:.4f}")
print(f"F1 Score:         {f1:.4f}")
print(f"Best F1 Threshold:{best_threshold:.2f}")
print(f"Best F1:          {best_f1:.4f}")

print("\nGenerated files:")

print(
    f"- {VALIDATION_METRICS_PATH}"
)

print(
    f"- {THRESHOLD_RESULTS_PATH}"
)

print(
    f"- {CONFUSION_MATRIX_PATH}"
)

print(
    f"- {ROC_CURVE_PATH}"
)

print(
    f"- {PR_CURVE_PATH}"
)

print("\nValidation finished successfully.")