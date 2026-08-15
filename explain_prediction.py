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
# 2. LOAD DATA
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

MODEL_PATH = "model/xgb_loan_default_pipeline.pkl"

pipeline = joblib.load(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 4. EXTRACT PREPROCESSOR AND MODEL
# ============================================================

preprocessor = pipeline.named_steps["preprocessor"]

model = pipeline.named_steps["model"]


# ============================================================
# 5. RECREATE TEST DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# ============================================================
# 6. SELECT ONE REAL TEST APPLICANT
# ============================================================

applicant = X_test.iloc[[0]]

actual_outcome = y_test.loc[applicant.index].iloc[0]


# ============================================================
# 7. DISPLAY APPLICANT
# ============================================================

print("\n" + "=" * 60)
print("APPLICANT INFORMATION")
print("=" * 60)

print(applicant.to_string(index=False))

print("\nActual outcome:", actual_outcome)


# ============================================================
# 8. MAKE PREDICTION
# ============================================================

probability = pipeline.predict_proba(applicant)[0][1]

prediction = int(probability >= 0.50)


# ============================================================
# 9. RISK LEVEL
# ============================================================

if probability >= 0.60:
    risk_level = "HIGH"
elif probability >= 0.30:
    risk_level = "MEDIUM"
else:
    risk_level = "LOW"


print("\n" + "=" * 60)
print("MODEL PREDICTION")
print("=" * 60)

print(f"Default Probability: {probability:.2%}")
print(f"Risk Level:          {risk_level}")

if prediction == 1:
    print("Prediction:           DEFAULT")
else:
    print("Prediction:           NO DEFAULT")


# ============================================================
# 10. TRANSFORM APPLICANT
# ============================================================

applicant_transformed = preprocessor.transform(applicant)

feature_names = preprocessor.get_feature_names_out()


# ============================================================
# 11. CLEAN FEATURE NAMES
# ============================================================

feature_names = [
    str(feature)
    .replace("[", "(")
    .replace("]", ")")
    .replace("<", "_lt_")
    for feature in feature_names
]


# ============================================================
# 12. CREATE TRANSFORMED DATAFRAME
# ============================================================

applicant_transformed = pd.DataFrame(
    applicant_transformed,
    columns=feature_names,
    index=applicant.index,
)


# ============================================================
# 13. CALCULATE SHAP VALUES
# ============================================================

print("\n" + "=" * 60)
print("CALCULATING SHAP EXPLANATION")
print("=" * 60)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(
    applicant_transformed
)


# ============================================================
# 14. CREATE SHAP RESULT TABLE
# ============================================================

shap_result = pd.DataFrame(
    {
        "feature": feature_names,
        "shap_value": shap_values[0],
        "abs_shap_value": abs(shap_values[0]),
    }
)


# ============================================================
# 15. REMOVE INACTIVE ONE-HOT FEATURES
# ============================================================

active_features = []

for index, row in shap_result.iterrows():

    feature = row["feature"]

    shap_value = row["shap_value"]

    transformed_value = applicant_transformed.iloc[
        0,
        index
    ]

    # Numerical features are always relevant.
    if feature.startswith("numerical__"):

        active_features.append(index)

    # Categorical one-hot features are relevant
    # only when their value is 1.
    elif feature.startswith("categorical__"):

        if transformed_value == 1:

            active_features.append(index)


shap_result = shap_result.loc[
    active_features
]


# ============================================================
# 16. CREATE HUMAN-READABLE FEATURE NAMES
# ============================================================

def clean_feature_name(feature):

    feature = feature.replace(
        "numerical__",
        ""
    )

    feature = feature.replace(
        "categorical__",
        ""
    )

    feature_mapping = {

        "loan_amnt":
            "Loan Amount",

        "term":
            "Loan Term",

        "int_rate":
            "Interest Rate",

        "installment":
            "Monthly Installment",

        "grade":
            "Credit Grade",

        "sub_grade":
            "Credit Sub-Grade",

        "emp_length":
            "Employment Length",

        "home_ownership":
            "Home Ownership",

        "annual_inc":
            "Annual Income",

        "verification_status":
            "Verification Status",

        "purpose":
            "Loan Purpose",

        "dti":
            "Debt-to-Income Ratio",

        "delinq_2yrs":
            "Delinquencies",

        "fico_range_low":
            "FICO Score (Low)",

        "fico_range_high":
            "FICO Score (High)",

        "inq_last_6mths":
            "Recent Credit Inquiries",

        "open_acc":
            "Open Credit Accounts",

        "pub_rec":
            "Public Records",

        "revol_bal":
            "Revolving Balance",

        "revol_util":
            "Revolving Utilization",

        "total_acc":
            "Total Credit Accounts",

        "loan_income_ratio":
            "Loan-to-Income Ratio",

        "open_account_ratio":
            "Open Account Ratio",

        "fico_average":
            "Average FICO Score",
    }

    if feature in feature_mapping:

        return feature_mapping[feature]

    # Handle categorical values such as:
    # grade_B
    # purpose_car
    # home_ownership_MORTGAGE

    if "_" in feature:

        parts = feature.split("_", 1)

        base_feature = parts[0]

        value = parts[1]

        category_mapping = {

            "grade":
                "Credit Grade",

            "sub":
                "Credit Sub-Grade",

            "term":
                "Loan Term",

            "purpose":
                "Loan Purpose",

            "home":
                "Home Ownership",

            "verification":
                "Verification Status",

            "emp":
                "Employment Length",
        }

        if base_feature in category_mapping:

            return (
                f"{category_mapping[base_feature]} "
                f"({value})"
            )

    return feature


shap_result["feature_name"] = shap_result[
    "feature"
].apply(clean_feature_name)


# ============================================================
# 17. SORT BY ABSOLUTE SHAP VALUE
# ============================================================

shap_result = shap_result.sort_values(
    by="abs_shap_value",
    ascending=False,
)


# ============================================================
# 18. RISK-INCREASING FACTORS
# ============================================================

risk_increasing = shap_result[
    shap_result["shap_value"] > 0
].head(5)


# ============================================================
# 19. RISK-REDUCING FACTORS
# ============================================================

risk_reducing = shap_result[
    shap_result["shap_value"] < 0
].head(5)


# ============================================================
# 20. DISPLAY RISK-INCREASING FACTORS
# ============================================================

print("\n" + "=" * 60)
print("FACTORS INCREASING DEFAULT RISK")
print("=" * 60)

if risk_increasing.empty:

    print("No significant risk-increasing factors.")

else:

    for _, row in risk_increasing.iterrows():

        print(
            f"{row['feature_name']:<35} "
            f"+{row['shap_value']:.4f}"
        )


# ============================================================
# 21. DISPLAY RISK-REDUCING FACTORS
# ============================================================

print("\n" + "=" * 60)
print("FACTORS REDUCING DEFAULT RISK")
print("=" * 60)

if risk_reducing.empty:

    print("No significant risk-reducing factors.")

else:

    for _, row in risk_reducing.iterrows():

        print(
            f"{row['feature_name']:<35} "
            f"{row['shap_value']:.4f}"
        )


# ============================================================
# 22. SAVE EXPLANATION
# ============================================================

output = shap_result[
    [
        "feature_name",
        "shap_value",
        "abs_shap_value",
    ]
]

OUTPUT_PATH = (
    "model/individual_shap_explanation.csv"
)

output.to_csv(
    OUTPUT_PATH,
    index=False,
)


# ============================================================
# 23. FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("EXPLANATION SAVED")
print("=" * 60)

print(
    f"Saved to: {OUTPUT_PATH}"
)