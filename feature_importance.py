import os

import pandas as pd
import joblib

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL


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
# 2. LOAD SAVED MODEL
# ============================================================

MODEL_PATH = "model/xgb_loan_default_pipeline.pkl"

print("=" * 60)
print("LOADING TRAINED MODEL")
print("=" * 60)

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 3. GET PREPROCESSOR AND MODEL
# ============================================================

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]


# ============================================================
# 4. GET TRANSFORMED FEATURE NAMES
# ============================================================

feature_names = preprocessor.get_feature_names_out()


# ============================================================
# 5. GET XGBOOST FEATURE IMPORTANCE
# ============================================================

importance_values = model.feature_importances_


# ============================================================
# 6. CREATE FEATURE IMPORTANCE DATAFRAME
# ============================================================

importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": importance_values,
    }
)


# ============================================================
# 7. SORT BY IMPORTANCE
# ============================================================

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False,
)


# ============================================================
# 8. DISPLAY TOP 20 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("TOP 20 MODEL FEATURES")
print("=" * 60)

print(
    importance_df.head(20).to_string(index=False)
)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

OUTPUT_PATH = "model/feature_importance.csv"

importance_df.to_csv(
    OUTPUT_PATH,
    index=False,
)

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE SAVED")
print("=" * 60)

print(f"Saved to: {OUTPUT_PATH}")