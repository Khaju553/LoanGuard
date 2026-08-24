import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "dataset" / "clean_loans.csv"

TABLE_NAME = "loan_features"


# ============================================================
# 2. REQUIRED MODEL FEATURES
# ============================================================

MODEL_FEATURES = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "loan_income_ratio",
    "open_account_ratio",
    "fico_average",
]

TARGET_COLUMN = "default_flag"


# ============================================================
# 3. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")


required_env_vars = [
    "DB_USER",
    "DB_PASSWORD",
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
]


missing_env_vars = [
    variable
    for variable in required_env_vars
    if not os.getenv(variable)
]


if missing_env_vars:
    raise RuntimeError(
        "Missing database environment variables: "
        + ", ".join(missing_env_vars)
    )


# ============================================================
# 4. CREATE DATABASE CONNECTION
# ============================================================

db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=os.getenv("DB_PORT"),
    database=os.getenv("DB_NAME"),
)


engine = create_engine(
    db_url,
    pool_pre_ping=True,
)


# ============================================================
# 5. LOAD CLEANED DATASET
# ============================================================

print("=" * 70)
print("LOAD FEATURES TO POSTGRESQL")
print("=" * 70)


if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found:\n{DATA_PATH}\n\n"
        "Run preprocess_loan_data.py first."
    )


print(f"\nLoading cleaned dataset:\n{DATA_PATH}")


df = pd.read_csv(
    DATA_PATH
)


print("\nDataset loaded successfully.")
print("Shape:", df.shape)


# ============================================================
# 6. NORMALIZE TARGET COLUMN
# ============================================================

# Some preprocessing versions may call the target "default".
# Training scripts expect "default_flag".

if "default_flag" not in df.columns:

    if "default" in df.columns:

        print(
            "\nRenaming target column:"
            "\ndefault -> default_flag"
        )

        df = df.rename(
            columns={
                "default": "default_flag"
            }
        )

    else:

        raise ValueError(
            "Target column not found. Expected either "
            "'default' or 'default_flag'."
        )


# ============================================================
# 7. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = (
    MODEL_FEATURES
    + [TARGET_COLUMN]
)


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    print(
        "\nERROR: Required columns are missing:"
    )

    for column in missing_columns:
        print(f"- {column}")

    raise ValueError(
        "Cleaned dataset does not match the "
        "expected LoanGuard feature schema."
    )


# ============================================================
# 8. KEEP ONLY PRODUCTION MODEL COLUMNS
# ============================================================

df = df[
    required_columns
].copy()


print(
    "\nFeature table shape after schema selection:",
    df.shape,
)


# ============================================================
# 9. VALIDATE TARGET
# ============================================================

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="raise",
).astype(int)


invalid_targets = (
    ~df[TARGET_COLUMN]
    .isin([0, 1])
)


if invalid_targets.any():
    raise ValueError(
        "default_flag must contain only 0 and 1."
    )


print("\nTarget distribution:")

print(
    df[TARGET_COLUMN]
    .value_counts()
    .sort_index()
)


# ============================================================
# 10. CHECK DUPLICATE / MISSING DATA
# ============================================================

print("\nMissing values by column:")

missing_values = (
    df.isna()
    .sum()
)

print(
    missing_values[
        missing_values > 0
    ]
)


duplicate_rows = (
    df.duplicated()
    .sum()
)


print(
    f"\nDuplicate rows: {duplicate_rows}"
)


# ============================================================
# 11. TEST DATABASE CONNECTION
# ============================================================

print("\nTesting PostgreSQL connection...")


with engine.connect() as connection:

    connection.execute(
        text("SELECT 1")
    )


print(
    "PostgreSQL connection successful."
)


# ============================================================
# 12. WRITE FEATURE TABLE
# ============================================================

print(
    f"\nWriting data to PostgreSQL table:"
    f"\n{TABLE_NAME}"
)


# loan_features is a generated training table.
# Replacing it makes this script repeatable/idempotent.

df.to_sql(
    name=TABLE_NAME,
    con=engine,
    if_exists="replace",
    index=False,
    method="multi",
    chunksize=2000,
)


print(
    "\nPostgreSQL write completed."
)


# ============================================================
# 13. VERIFY TABLE ROW COUNT
# ============================================================

verification_query = text(
    f"""
    SELECT COUNT(*)
    FROM {TABLE_NAME}
    """
)


with engine.connect() as connection:

    database_row_count = (
        connection.execute(
            verification_query
        )
        .scalar_one()
    )


csv_row_count = len(df)


print("\n" + "=" * 70)
print("LOAD VERIFICATION")
print("=" * 70)

print(
    f"CSV rows:        {csv_row_count}"
)

print(
    f"PostgreSQL rows: {database_row_count}"
)


if database_row_count != csv_row_count:

    raise RuntimeError(
        "Row-count verification failed."
    )


# ============================================================
# 14. VERIFY TABLE COLUMNS
# ============================================================

column_query = text(
    """
    SELECT
        column_name
    FROM information_schema.columns
    WHERE table_name = :table_name
    ORDER BY ordinal_position
    """
)


with engine.connect() as connection:

    database_columns = [
        row[0]
        for row in connection.execute(
            column_query,
            {
                "table_name": TABLE_NAME
            },
        )
    ]


print("\nPostgreSQL columns:")

for column in database_columns:
    print(f"- {column}")


if database_columns != required_columns:

    raise RuntimeError(
        "PostgreSQL table schema does not match "
        "the expected LoanGuard feature schema."
    )


# ============================================================
# 15. COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE LOAD COMPLETE")
print("=" * 70)

print(
    f"\nTable: {TABLE_NAME}"
)

print(
    f"Rows: {database_row_count}"
)

print(
    f"Features: {len(MODEL_FEATURES)}"
)

print(
    f"Target: {TARGET_COLUMN}"
)

print(
    "\nLoanGuard training data is now ready."
)

print(
    "\nNext command:"
)

print(
    "python train_model.py"
)