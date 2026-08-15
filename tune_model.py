import os
import joblib
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from xgboost import XGBClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

print("=" * 70)
print("XGBOOST HYPERPARAMETER TUNING")
print("=" * 70)

RANDOM_STATE = 42

BASELINE_MODEL_PATH = (
    "model/xgb_loan_default_pipeline.pkl"
)

TUNED_MODEL_PATH = (
    "model/xgb_loan_default_tuned_pipeline.pkl"
)

TUNING_RESULTS_PATH = (
    "model/hyperparameter_tuning_results.csv"
)


# ============================================================
# 2. LOAD DATABASE CREDENTIALS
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
# 3. LOAD DATA FROM POSTGRESQL
# ============================================================

print("\nLoading data from PostgreSQL...")

query = "SELECT * FROM loan_features"

df = pd.read_sql(
    query,
    engine,
)

print("Dataset shape:", df.shape)


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop(
    columns=["default_flag"]
)

y = df["default_flag"].astype(int)

print("\nFeatures:", X.shape)
print("Target:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


# ============================================================
# 5. IDENTIFY FEATURES
# ============================================================

categorical_features = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
]

numerical_features = [
    column
    for column in X.columns
    if column not in categorical_features
]


print("\nCategorical features:")
print(categorical_features)

print("\nNumerical features:")
print(numerical_features)


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# ============================================================
# 7. HANDLE CLASS IMBALANCE
# ============================================================

negative_class = (
    y_train == 0
).sum()

positive_class = (
    y_train == 1
).sum()

scale_pos_weight = (
    negative_class / positive_class
)

print(
    "\nScale Pos Weight:",
    scale_pos_weight,
)


# ============================================================
# 8. PREPROCESSING
# ============================================================

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ]
)


numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            ),
        ),
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            categorical_pipeline,
            categorical_features,
        ),
        (
            "numerical",
            numerical_pipeline,
            numerical_features,
        ),
    ]
)


# ============================================================
# 9. BASE XGBOOST MODEL
# ============================================================

xgb_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="auc",
    scale_pos_weight=scale_pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


# ============================================================
# 10. COMPLETE PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "model",
            xgb_model,
        ),
    ]
)


# ============================================================
# 11. HYPERPARAMETER SEARCH SPACE
# ============================================================

param_distributions = {

    "model__n_estimators": [
        200,
        300,
        400,
        500,
    ],

    "model__max_depth": [
        3,
        4,
        5,
        6,
        7,
    ],

    "model__learning_rate": [
        0.02,
        0.03,
        0.05,
        0.08,
        0.10,
    ],

    "model__subsample": [
        0.7,
        0.8,
        0.9,
        1.0,
    ],

    "model__colsample_bytree": [
        0.7,
        0.8,
        0.9,
        1.0,
    ],

    "model__min_child_weight": [
        1,
        3,
        5,
        7,
    ],

    "model__gamma": [
        0,
        0.1,
        0.2,
        0.5,
    ],
}


# ============================================================
# 12. CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE,
)


# ============================================================
# 13. RANDOMIZED SEARCH
# ============================================================

print("\n" + "=" * 70)
print("STARTING RANDOMIZED SEARCH")
print("=" * 70)

print("\nThis may take some time.")

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="roc_auc",
    cv=cv,
    verbose=2,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    return_train_score=True,
)


search.fit(
    X_train,
    y_train,
)


# ============================================================
# 14. BEST PARAMETERS
# ============================================================

print("\n" + "=" * 70)
print("BEST PARAMETERS")
print("=" * 70)

print(
    search.best_params_
)

print(
    f"\nBest Cross-Validation ROC-AUC: "
    f"{search.best_score_:.4f}"
)


# ============================================================
# 15. SAVE SEARCH RESULTS
# ============================================================

results_df = pd.DataFrame(
    search.cv_results_
)

results_df = results_df.sort_values(
    by="rank_test_score"
)

results_df.to_csv(
    TUNING_RESULTS_PATH,
    index=False,
)

print(
    f"\nSaved tuning results to:"
    f"\n{TUNING_RESULTS_PATH}"
)


# ============================================================
# 16. EVALUATE TUNED MODEL ON TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING TUNED MODEL")
print("=" * 70)

best_pipeline = search.best_estimator_

y_probability = (
    best_pipeline.predict_proba(
        X_test
    )[:, 1]
)


# Use 0.50 initially.
# Threshold optimization will happen AFTER tuning.
threshold = 0.50

y_pred = (
    y_probability >= threshold
).astype(int)


# ============================================================
# 17. CALCULATE METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    y_probability,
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


print("\n" + "=" * 70)
print("TUNED MODEL PERFORMANCE")
print("=" * 70)

print(
    f"ROC-AUC:  {roc_auc:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"F1 Score:  {f1:.4f}"
)


# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
        zero_division=0,
    )
)


# ============================================================
# 19. COMPARE WITH BASELINE MODEL
# ============================================================

print("\n" + "=" * 70)
print("BASELINE VS TUNED MODEL")
print("=" * 70)

baseline_pipeline = joblib.load(
    BASELINE_MODEL_PATH
)

baseline_probability = (
    baseline_pipeline.predict_proba(
        X_test
    )[:, 1]
)

baseline_prediction = (
    baseline_probability >= 0.50
).astype(int)


baseline_roc_auc = roc_auc_score(
    y_test,
    baseline_probability,
)

baseline_f1 = f1_score(
    y_test,
    baseline_prediction,
    zero_division=0,
)


print(
    f"\nBaseline ROC-AUC: "
    f"{baseline_roc_auc:.4f}"
)

print(
    f"Tuned ROC-AUC:    "
    f"{roc_auc:.4f}"
)

print(
    f"\nBaseline F1:      "
    f"{baseline_f1:.4f}"
)

print(
    f"Tuned F1:         "
    f"{f1:.4f}"
)


roc_auc_difference = (
    roc_auc - baseline_roc_auc
)

f1_difference = (
    f1 - baseline_f1
)


print(
    f"\nROC-AUC improvement: "
    f"{roc_auc_difference:+.4f}"
)

print(
    f"F1 improvement:      "
    f"{f1_difference:+.4f}"
)


# ============================================================
# 20. SAVE TUNED MODEL
# ============================================================

joblib.dump(
    best_pipeline,
    TUNED_MODEL_PATH,
)

print(
    f"\nTuned model saved to:"
    f"\n{TUNED_MODEL_PATH}"
)


# ============================================================
# 21. FINAL DECISION
# ============================================================

print("\n" + "=" * 70)
print("TUNING COMPLETE")
print("=" * 70)

if roc_auc > baseline_roc_auc:

    print(
        "\nThe tuned model improved ROC-AUC "
        "over the baseline."
    )

else:

    print(
        "\nThe tuned model did NOT improve "
        "ROC-AUC over the baseline."
    )


if f1 > baseline_f1:

    print(
        "The tuned model improved F1 "
        "at threshold 0.50."
    )

else:

    print(
        "The tuned model did NOT improve "
        "F1 at threshold 0.50."
    )


print(
    "\nNext step: compare the tuned model "
    "with the baseline and optimize the "
    "decision threshold."
)