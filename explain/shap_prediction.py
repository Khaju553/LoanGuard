import numpy as np
import pandas as pd
import shap


def explain_prediction(
    pipeline,
    input_data,
    top_n=5,
):
    """
    Generate a SHAP explanation for one applicant prediction.

    Parameters
    ----------
    pipeline : sklearn Pipeline
        The same trained production pipeline used for prediction.

    input_data : pandas.DataFrame
        One-row applicant DataFrame containing the original model features.

    top_n : int
        Number of top risk-increasing and risk-reducing features to return.

    Returns
    -------
    dict
        SHAP explanation containing:
        - all_features
        - risk_increasing
        - risk_reducing
    """

    # --------------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------------

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a pandas DataFrame.")

    if len(input_data) != 1:
        raise ValueError(
            "SHAP explanation currently supports exactly one applicant."
        )

    # --------------------------------------------------------
    # 2. Get preprocessing and model from pipeline
    # --------------------------------------------------------

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # --------------------------------------------------------
    # 3. Transform applicant using the SAME preprocessing
    #    used by the production model
    # --------------------------------------------------------

    transformed_data = preprocessor.transform(input_data)

    # Convert sparse matrix to dense matrix if necessary
    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    # --------------------------------------------------------
    # 4. Get transformed feature names
    # --------------------------------------------------------

    feature_names = preprocessor.get_feature_names_out()

    # --------------------------------------------------------
    # 5. Create SHAP TreeExplainer
    # --------------------------------------------------------

    explainer = shap.TreeExplainer(model)

    # --------------------------------------------------------
    # 6. Calculate SHAP values
    # --------------------------------------------------------

    shap_values = explainer.shap_values(
        transformed_data
    )

    # --------------------------------------------------------
    # 7. Handle different SHAP output formats
    # --------------------------------------------------------

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    # Some SHAP versions return:
    #
    # (samples, features)
    #
    # while others may return:
    #
    # (samples, features, classes)
    #

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # We have exactly one applicant
    values = shap_values[0]

    # --------------------------------------------------------
    # 8. Create SHAP result DataFrame
    # --------------------------------------------------------

    result = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": values,
        }
    )

    result["abs_shap_value"] = (
        result["shap_value"].abs()
    )

    # --------------------------------------------------------
    # 9. Remove inactive one-hot encoded features
    #
    # Example:
    #
    # grade_A = 0
    # grade_B = 0
    # grade_C = 1
    #
    # We don't want to display the zero-valued categories.
    # --------------------------------------------------------

    transformed_row = transformed_data[0]

    result["feature_value"] = transformed_row

    active_features = result[
        result["feature_value"] != 0
    ].copy()

    # --------------------------------------------------------
    # 10. Convert feature names into human-readable names
    # --------------------------------------------------------

    def readable_feature_name(feature):
        name = feature

        # Remove transformer prefixes
        name = name.replace(
            "numerical__",
            ""
        )

        name = name.replace(
            "categorical__",
            ""
        )

        # Common feature names
        replacements = {
            "int_rate": "Interest Rate",
            "dti": "Debt-to-Income Ratio",
            "fico_range_low": "FICO Score",
            "fico_range_high": "FICO Score High",
            "fico_average": "Average FICO Score",
            "loan_amnt": "Loan Amount",
            "installment": "Monthly Installment",
            "annual_inc": "Annual Income",
            "loan_income_ratio": "Loan-to-Income Ratio",
            "open_account_ratio": "Open Account Ratio",
            "open_acc": "Open Accounts",
            "total_acc": "Total Accounts",
            "revol_bal": "Revolving Balance",
            "revol_util": "Revolving Utilization",
            "inq_last_6mths": "Recent Credit Inquiries",
            "delinq_2yrs": "Delinquencies",
            "pub_rec": "Public Records",
            "term_ 36 months": "Loan Term (36 months)",
            "term_ 60 months": "Loan Term (60 months)",
        }

        if name in replacements:
            return replacements[name]

        # Handle one-hot encoded categorical values
        if name.startswith("grade_"):
            grade = name.replace(
                "grade_",
                ""
            )
            return f"Credit Grade ({grade})"

        if name.startswith("sub_grade_"):
            sub_grade = name.replace(
                "sub_grade_",
                ""
            )
            return f"Credit Sub-Grade ({sub_grade})"

        if name.startswith("home_ownership_"):
            value = name.replace(
                "home_ownership_",
                ""
            )
            return f"Home Ownership ({value})"

        if name.startswith("verification_status_"):
            value = name.replace(
                "verification_status_",
                ""
            )
            return f"Verification Status ({value})"

        if name.startswith("purpose_"):
            value = name.replace(
                "purpose_",
                ""
            )
            return f"Loan Purpose ({value})"

        if name.startswith("emp_length_"):
            value = name.replace(
                "emp_length_",
                ""
            )
            return f"Employment Length ({value})"

        # Fallback
        return name.replace("_", " ").title()

    active_features["feature_name"] = (
        active_features["feature"]
        .apply(readable_feature_name)
    )

    # --------------------------------------------------------
    # 11. Sort by SHAP importance
    # --------------------------------------------------------

    active_features = active_features.sort_values(
        by="abs_shap_value",
        ascending=False,
    )

    # --------------------------------------------------------
    # 12. Risk-increasing features
    #
    # Positive SHAP value:
    # pushes prediction toward default.
    # --------------------------------------------------------

    risk_increasing = (
        active_features[
            active_features["shap_value"] > 0
        ]
        .sort_values(
            by="abs_shap_value",
            ascending=False,
        )
        .head(top_n)
        .copy()
    )

    # --------------------------------------------------------
    # 13. Risk-reducing features
    #
    # Negative SHAP value:
    # pushes prediction away from default.
    # --------------------------------------------------------

    risk_reducing = (
        active_features[
            active_features["shap_value"] < 0
        ]
        .sort_values(
            by="abs_shap_value",
            ascending=False,
        )
        .head(top_n)
        .copy()
    )

    # --------------------------------------------------------
    # 14. Format output
    # --------------------------------------------------------

    return {
        "all_features": active_features[
            [
                "feature_name",
                "shap_value",
                "abs_shap_value",
                "feature_value",
            ]
        ].reset_index(drop=True),

        "risk_increasing": risk_increasing[
            [
                "feature_name",
                "shap_value",
                "abs_shap_value",
                "feature_value",
            ]
        ].reset_index(drop=True),

        "risk_reducing": risk_reducing[
            [
                "feature_name",
                "shap_value",
                "abs_shap_value",
                "feature_value",
            ]
        ].reset_index(drop=True),
    }