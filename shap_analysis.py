import os

import joblib
import pandas as pd
import shap

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sklearn.model_selection import train_test_split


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
# 2. LOAD DATA FROM POSTGRESQL
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

query = "SELECT * FROM loan_features"

df = pd.read_sql(query, engine)

X = df.drop(columns=["default_flag"])
y = df["default_flag"].astype(int)

print("Dataset shape:", df.shape)


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

print("\n" + "=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)

MODEL_PATH = "model/xgb_loan_default_pipeline.pkl"

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 4. EXTRACT PREPROCESSOR AND XGBOOST MODEL
# ============================================================

preprocessor = pipeline.named_steps["preprocessor"]

model = pipeline.named_steps["model"]


# ============================================================
# 5. CREATE TRAIN / TEST SPLIT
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
# 6. TRANSFORM TEST DATA
# ============================================================

print("\nTransforming test data...")

X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()


# ============================================================
# 7. CLEAN FEATURE NAMES
# ============================================================

# XGBoost does not allow certain characters such as:
# [, ] and < in feature names.

feature_names = [
    str(feature)
    .replace("[", "(")
    .replace("]", ")")
    .replace("<", "_lt_")
    for feature in feature_names
]


# ============================================================
# 8. CREATE TRANSFORMED DATAFRAME
# ============================================================

X_test_transformed = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index,
)

print("Transformed shape:", X_test_transformed.shape)


# ============================================================
# 9. CREATE SHAP EXPLAINER
# ============================================================

print("\n" + "=" * 60)
print("CREATING SHAP EXPLAINER")
print("=" * 60)

explainer = shap.TreeExplainer(model)

print("SHAP explainer created.")


# ============================================================
# 10. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    X_test_transformed
)

print("SHAP analysis completed.")


# ============================================================
# 11. CALCULATE GLOBAL SHAP IMPORTANCE
# ============================================================

shap_importance = pd.DataFrame(
    {
        "feature": feature_names,
        "mean_abs_shap": abs(shap_values).mean(axis=0),
    }
)


# ============================================================
# 12. SORT FEATURES BY IMPORTANCE
# ============================================================

shap_importance = shap_importance.sort_values(
    by="mean_abs_shap",
    ascending=False,
)


# ============================================================
# 13. DISPLAY TOP 20 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("TOP 20 SHAP FEATURES")
print("=" * 60)

print(
    shap_importance.head(20).to_string(
        index=False
    )
)


# ============================================================
# 14. SAVE SHAP RESULTS
# ============================================================

OUTPUT_PATH = "model/shap_feature_importance.csv"

shap_importance.to_csv(
    OUTPUT_PATH,
    index=False,
)


# ============================================================
# 15. FINISH
# ============================================================

print("\n" + "=" * 60)
print("SHAP RESULTS SAVED")
print("=" * 60)

print(f"Saved to: {OUTPUT_PATH}")