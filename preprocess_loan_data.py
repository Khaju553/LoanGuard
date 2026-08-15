import pandas as pd

DATASET_PATH = "dataset/accepted_2007_to_2018Q4.csv.gz"

# --------------------------------------------------
# 1. Load 100,000 rows
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(
    DATASET_PATH,
    nrows=100_000,
    low_memory=False
)

print(f"Raw dataset shape: {df.shape}")


# --------------------------------------------------
# 2. Keep only loans with a known final outcome
# --------------------------------------------------

valid_statuses = [
    "Fully Paid",
    "Charged Off",
    "Default"
]

df = df[df["loan_status"].isin(valid_statuses)].copy()

print(f"After selecting final outcomes: {df.shape}")


# --------------------------------------------------
# 3. Create binary target
# --------------------------------------------------

df["default"] = df["loan_status"].isin(
    ["Charged Off", "Default"]
).astype(int)

print("\nTarget distribution:")
print(df["default"].value_counts())


# --------------------------------------------------
# 4. Select features available for credit assessment
# --------------------------------------------------

features = [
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
    "total_acc"
]

df = df[features + ["loan_status", "default"]].copy()

print(f"\nAfter feature selection: {df.shape}")


# --------------------------------------------------
# 5. Check missing values
# --------------------------------------------------

print("\nMissing values:")
print(
    df.isnull()
      .sum()
      .sort_values(ascending=False)
)


# --------------------------------------------------
# 6. Remove rows with missing critical values
# --------------------------------------------------

critical_columns = [
    "loan_amnt",
    "int_rate",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high"
]

df = df.dropna(
    subset=critical_columns
).copy()


# --------------------------------------------------
# 7. Fill missing numeric values
# --------------------------------------------------

numeric_columns = [
    "installment",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc"
]

for column in numeric_columns:
    df[column] = df[column].fillna(
        df[column].median()
    )


# --------------------------------------------------
# 8. Fill missing categorical values
# --------------------------------------------------

categorical_columns = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose"
]

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")


# --------------------------------------------------
# 9. Final validation
# --------------------------------------------------

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nFinal target distribution:")
print(df["default"].value_counts())

print("\nFinal dataset preview:")
print(df.head())
# --------------------------------------------------
# 10. Save cleaned dataset
# --------------------------------------------------

# Rename target column for PostgreSQL compatibility
df = df.rename(columns={"default": "default_flag"})

OUTPUT_PATH = "dataset/clean_loans.csv"

df.to_csv(
    OUTPUT_PATH,
    index=False
)

print(f"\nClean dataset saved to: {OUTPUT_PATH}")