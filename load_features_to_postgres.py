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

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "clean_loans.csv"
)

TABLE_NAME = "loan_features"


# ============================================================
# 2. MODEL FEATURE SCHEMA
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

load_dotenv(
    PROJECT_ROOT / ".env"
)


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
# 4. DATABASE CONNECTION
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
# 5. LOAD CLEAN DATASET
# ============================================================

print("=" * 70)
print("LOAD FEATURES TO POSTGRESQL")
print("=" * 70)


if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Cleaned dataset not found:\n"
        f"{DATA_PATH}\n\n"
        "Run preprocess_loan_data.py first."
    )


print(
    f"\nLoading cleaned dataset:\n"
    f"{DATA_PATH}"
)


df = pd.read_csv(
    DATA_PATH
)


print(
    "\nDataset loaded successfully."
)

print(
    "Shape:",
    df.shape,
)


print(
    "\nInput columns:"
)

for column in df.columns:
    print(f"- {column}")


# ============================================================
# 6. NORMALIZE TARGET COLUMN
# ============================================================

if TARGET_COLUMN not in df.columns:

    if "default" in df.columns:

        print(
            "\nRenaming target column:"
        )

        print(
            "default -> default_flag"
        )

        df = df.rename(
            columns={
                "default": TARGET_COLUMN
            }
        )

    else:

        raise ValueError(
            "Target column not found. "
            "Expected 'default' or "
            "'default_flag'."
        )


# ============================================================
# 7. VALIDATE RAW FEATURES NEEDED FOR ENGINEERING
# ============================================================

engineering_source_columns = [
    "loan_amnt",
    "annual_inc",
    "open_acc",
    "total_acc",
    "fico_range_low",
    "fico_range_high",
]


missing_engineering_columns = [
    column
    for column in engineering_source_columns
    if column not in df.columns
]


if missing_engineering_columns:

    raise ValueError(
        "Cannot calculate engineered features. "
        "Missing source columns: "
        + ", ".join(
            missing_engineering_columns
        )
    )


# ============================================================
# 8. FEATURE ENGINEERING
# ============================================================

print(
    "\nCreating engineered features..."
)


# ------------------------------------------------------------
# Loan-to-income ratio
# ------------------------------------------------------------

df["loan_income_ratio"] = (
    df["loan_amnt"]
    .div(
        df["annual_inc"]
        .where(
            df["annual_inc"] > 0
        )
    )
    .mul(100)
    .fillna(0)
)


# ------------------------------------------------------------
# Open-account ratio
# ------------------------------------------------------------

df["open_account_ratio"] = (
    df["open_acc"]
    .div(
        df["total_acc"]
        .where(
            df["total_acc"] > 0
        )
    )
    .mul(100)
    .fillna(0)
)


# ------------------------------------------------------------
# Average FICO score
# ------------------------------------------------------------

df["fico_average"] = (
    df["fico_range_low"]
    + df["fico_range_high"]
) / 2


print(
    "Engineered features created:"
)

print(
    "- loan_income_ratio"
)

print(
    "- open_account_ratio"
)

print(
    "- fico_average"
)


# ============================================================
# 9. VALIDATE COMPLETE MODEL SCHEMA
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
        "\nERROR: Required columns "
        "are still missing:"
    )

    for column in missing_columns:
        print(f"- {column}")

    raise ValueError(
        "Dataset does not match the "
        "LoanGuard model schema."
    )


# ============================================================
# 10. KEEP ONLY MODEL FEATURES + TARGET
# ============================================================

df = df[
    required_columns
].copy()


print(
    "\nFinal feature table shape:",
    df.shape,
)


print(
    "\nExpected columns:",
    len(required_columns),
)


# ============================================================
# 11. VALIDATE TARGET
# ============================================================

df[TARGET_COLUMN] = (
    pd.to_numeric(
        df[TARGET_COLUMN],
        errors="raise",
    )
    .astype(int)
)


invalid_target = (
    ~df[TARGET_COLUMN]
    .isin([0, 1])
)


if invalid_target.any():

    raise ValueError(
        "default_flag must contain "
        "only 0 and 1."
    )


print(
    "\nTarget distribution:"
)

print(
    df[TARGET_COLUMN]
    .value_counts()
    .sort_index()
)


# ============================================================
# 12. DATA QUALITY CHECKS
# ============================================================

print(
    "\nMissing values:"
)


missing_values = (
    df.isna()
    .sum()
)


missing_values = (
    missing_values[
        missing_values > 0
    ]
)


if missing_values.empty:

    print(
        "No missing values found."
    )

else:

    print(
        missing_values
    )


duplicate_rows = (
    df.duplicated()
    .sum()
)


print(
    f"\nDuplicate rows: "
    f"{duplicate_rows}"
)


# ============================================================
# 13. DATABASE CONNECTION TEST
# ============================================================

print(
    "\nTesting PostgreSQL connection..."
)


with engine.connect() as connection:

    connection.execute(
        text(
            "SELECT 1"
        )
    )


print(
    "PostgreSQL connection successful."
)


# ============================================================
# 14. WRITE DATA TO POSTGRESQL
# ============================================================

print(
    f"\nWriting feature data to table:"
)

print(
    TABLE_NAME
)


df.to_sql(
    name=TABLE_NAME,
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=2000,
)


print(
    "\nPostgreSQL write completed."
)


# ============================================================
# 15. VERIFY ROW COUNT
# ============================================================

row_count_query = text(
    f"""
    SELECT COUNT(*)
    FROM {TABLE_NAME}
    """
)


with engine.connect() as connection:

    database_row_count = (
        connection
        .execute(
            row_count_query
        )
        .scalar_one()
    )


csv_row_count = len(df)


print(
    "\n" + "=" * 70
)

print(
    "LOAD VERIFICATION"
)

print(
    "=" * 70
)


print(
    f"CSV rows:        "
    f"{csv_row_count}"
)

print(
    f"PostgreSQL rows: "
    f"{database_row_count}"
)


if (
    database_row_count
    != csv_row_count
):

    raise RuntimeError(
        "Row-count verification failed."
    )


# ============================================================
# 16. VERIFY DATABASE COLUMNS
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
                "table_name":
                    TABLE_NAME
            },
        )
    ]


print(
    "\nPostgreSQL columns:"
)


for column in database_columns:

    print(
        f"- {column}"
    )


if database_columns != required_columns:

    raise RuntimeError(
        "PostgreSQL schema does not "
        "match the expected "
        "LoanGuard feature schema."
    )


# ============================================================
# 17. VERIFY SAMPLE DATA
# ============================================================

sample_query = text(
    f"""
    SELECT
        loan_amnt,
        annual_inc,
        loan_income_ratio,
        open_acc,
        total_acc,
        open_account_ratio,
        fico_range_low,
        fico_range_high,
        fico_average,
        default_flag
    FROM {TABLE_NAME}
    LIMIT 5
    """
)


with engine.connect() as connection:

    sample_df = pd.read_sql(
        sample_query,
        connection,
    )


print(
    "\nSample engineered data:"
)

print(
    sample_df.to_string(
        index=False
    )
)


# ============================================================
# 18. COMPLETE
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "FEATURE LOAD COMPLETE"
)

print(
    "=" * 70
)


print(
    f"\nTable: "
    f"{TABLE_NAME}"
)

print(
    f"Rows: "
    f"{database_row_count}"
)

print(
    f"Model features: "
    f"{len(MODEL_FEATURES)}"
)

print(
    f"Target: "
    f"{TARGET_COLUMN}"
)


print(
    "\nLoanGuard training data "
    "is ready."
)


print(
    "\nPipeline:"
)

print(
    "clean_loans.csv"
)

print(
    "    -> feature engineering"
)

print(
    "    -> PostgreSQL loan_features"
)

print(
    "    -> train_model.py"
)


print(
    "\nNext command:"
)

print(
    "python train_model.py"
)