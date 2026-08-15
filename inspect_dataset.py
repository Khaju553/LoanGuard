import pandas as pd

DATASET_PATH = "dataset/accepted_2007_to_2018Q4.csv.gz"

# Read only 100,000 rows
df = pd.read_csv(
    DATASET_PATH,
    nrows=100_000,
    low_memory=False
)

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("LOAN STATUS DISTRIBUTION")
print("=" * 60)
print(df["loan_status"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum().sort_values(ascending=False).head(20))