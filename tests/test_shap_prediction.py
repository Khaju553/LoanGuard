import joblib
import pandas as pd

from explain.shap_prediction import explain_prediction


MODEL_PATH = "model/xgb_loan_default_tuned_pipeline.pkl"


def test_shap_prediction_explanation():

    # Load production model
    pipeline = joblib.load(MODEL_PATH)

    # Create one applicant using the same structure
    # as the model's expected input.
    input_data = pd.DataFrame([
        {
            "loan_amnt": 3000.0,
            "term": "36 months",
            "int_rate": 12.05,
            "installment": 99.72,
            "grade": "C",
            "sub_grade": "C1",
            "emp_length": "6 years",
            "home_ownership": "MORTGAGE",
            "annual_inc": 40000.0,
            "verification_status": "Source Verified",
            "purpose": "car",
            "dti": 11.76,
            "delinq_2yrs": 0.0,
            "fico_range_low": 685.0,
            "fico_range_high": 689.0,
            "inq_last_6mths": 1.0,
            "open_acc": 8.0,
            "pub_rec": 0.0,
            "revol_bal": 2326.0,
            "revol_util": 24.2,
            "total_acc": 10.0,

            # Engineered features
            "loan_income_ratio": 7.5,
            "open_account_ratio": 80.0,
            "fico_average": 687.0,
        }
    ])

    result = explain_prediction(
        pipeline=pipeline,
        input_data=input_data,
        top_n=5,
    )

    # Basic validation
    assert isinstance(result, dict)

    assert "all_features" in result
    assert "risk_increasing" in result
    assert "risk_reducing" in result

    assert not result["all_features"].empty

    print("\nRisk increasing:")
    print(result["risk_increasing"])

    print("\nRisk reducing:")
    print(result["risk_reducing"])