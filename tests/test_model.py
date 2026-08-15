import os
import joblib
import pandas as pd


MODEL_PATH = "model/xgb_loan_default_tuned_pipeline.pkl"


def test_model_file_exists():
    """
    Test 1:
    Verify that the tuned XGBoost model exists.
    """
    assert os.path.exists(MODEL_PATH), (
        f"Model file not found: {MODEL_PATH}"
    )


def test_model_can_be_loaded():
    """
    Test 2:
    Verify that the trained pipeline can be loaded successfully.
    """
    model = joblib.load(MODEL_PATH)

    assert model is not None


def test_model_has_prediction_methods():
    """
    Test 3:
    Verify that the loaded model behaves like a
    scikit-learn prediction pipeline.
    """
    model = joblib.load(MODEL_PATH)

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_model_prediction_probability_range():
    """
    Test 4:
    Verify that the model produces a valid probability
    between 0 and 1 for a sample applicant.
    """

    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame(
        [
            {
                "loan_amnt": 15000.0,
                "term": "36 months",
                "int_rate": 15.5,
                "installment": 520.0,
                "grade": "C",
                "sub_grade": "C3",
                "emp_length": "5 years",
                "home_ownership": "RENT",
                "annual_inc": 50000.0,
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "dti": 20.5,
                "delinq_2yrs": 0,
                "fico_range_low": 680.0,
                "fico_range_high": 684.0,
                "inq_last_6mths": 1,
                "open_acc": 8,
                "pub_rec": 0,
                "revol_bal": 12000.0,
                "revol_util": 55.5,
                "total_acc": 20,
                "loan_income_ratio": 30.0,
                "open_account_ratio": 40.0,
                "fico_average": 682.0,
            }
        ]
    )

    probability = model.predict_proba(sample)[0][1]

    assert 0.0 <= probability <= 1.0


def test_model_prediction_is_binary():
    """
    Test 5:
    Verify that the model returns a binary prediction.
    """

    model = joblib.load(MODEL_PATH)

    sample = pd.DataFrame(
        [
            {
                "loan_amnt": 15000.0,
                "term": "36 months",
                "int_rate": 15.5,
                "installment": 520.0,
                "grade": "C",
                "sub_grade": "C3",
                "emp_length": "5 years",
                "home_ownership": "RENT",
                "annual_inc": 50000.0,
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "dti": 20.5,
                "delinq_2yrs": 0,
                "fico_range_low": 680.0,
                "fico_range_high": 684.0,
                "inq_last_6mths": 1,
                "open_acc": 8,
                "pub_rec": 0,
                "revol_bal": 12000.0,
                "revol_util": 55.5,
                "total_acc": 20,
                "loan_income_ratio": 30.0,
                "open_account_ratio": 40.0,
                "fico_average": 682.0,
            }
        ]
    )

    prediction = model.predict(sample)[0]

    assert prediction in [0, 1]