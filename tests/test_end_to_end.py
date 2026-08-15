import joblib

from prediction import (
    create_input_dataframe,
    generate_prediction,
)


# ============================================================
# END-TO-END PREDICTION TEST
# ============================================================

MODEL_PATH = (
    "model/xgb_loan_default_tuned_pipeline.pkl"
)

DECISION_THRESHOLD = 0.55


def test_end_to_end_prediction():
    """
    Test the complete LoanGuard prediction workflow.

    Flow:
        Applicant data
        -> feature engineering
        -> input DataFrame
        -> model prediction
        -> probability
        -> risk classification
        -> decision
    """

    # ========================================================
    # 1. LOAD PRODUCTION MODEL
    # ========================================================

    pipeline = joblib.load(
        MODEL_PATH
    )

    # ========================================================
    # 2. CREATE SAMPLE APPLICANT
    # ========================================================

    input_data = create_input_dataframe(
        loan_amnt=15000.0,
        term="36 months",
        int_rate=15.5,
        installment=520.0,
        grade="C",
        sub_grade="C3",
        emp_length="5 years",
        home_ownership="RENT",
        annual_inc=50000.0,
        verification_status="Verified",
        purpose="debt_consolidation",
        dti=20.5,
        delinq_2yrs=0,
        fico_range_low=680.0,
        fico_range_high=684.0,
        inq_last_6mths=1,
        open_acc=8,
        pub_rec=0,
        revol_bal=12000.0,
        revol_util=55.5,
        total_acc=20,
    )

    # ========================================================
    # 3. VERIFY INPUT DATA
    # ========================================================

    assert input_data is not None

    assert len(input_data) == 1

    assert "loan_income_ratio" in input_data.columns

    assert "open_account_ratio" in input_data.columns

    assert "fico_average" in input_data.columns

    # ========================================================
    # 4. GENERATE COMPLETE PREDICTION
    # ========================================================

    result = generate_prediction(
        pipeline=pipeline,
        input_data=input_data,
        threshold=DECISION_THRESHOLD,
    )

    # ========================================================
    # 5. VERIFY RESULT STRUCTURE
    # ========================================================

    assert isinstance(result, dict)

    assert "probability" in result

    assert "prediction" in result

    assert "risk_level" in result

    assert "decision" in result

    assert "threshold" in result

    # ========================================================
    # 6. VERIFY PROBABILITY
    # ========================================================

    probability = result["probability"]

    assert isinstance(
        probability,
        float,
    )

    assert 0.0 <= probability <= 1.0

    # ========================================================
    # 7. VERIFY BINARY PREDICTION
    # ========================================================

    assert result["prediction"] in (
        0,
        1,
    )

    # ========================================================
    # 8. VERIFY RISK CLASSIFICATION
    # ========================================================

    assert result["risk_level"] in (
        "LOW",
        "MEDIUM",
        "HIGH",
    )

    # ========================================================
    # 9. VERIFY DECISION
    # ========================================================

    expected_prediction = int(
        probability >= DECISION_THRESHOLD
    )

    assert (
        result["prediction"]
        == expected_prediction
    )

    # ========================================================
    # 10. VERIFY DECISION TEXT
    # ========================================================

    if expected_prediction == 1:

        assert (
            result["decision"]
            == "HIGH RISK"
        )

    else:

        assert (
            result["decision"]
            == "NO DEFAULT"
        )

    # ========================================================
    # 11. VERIFY THRESHOLD
    # ========================================================

    assert (
        result["threshold"]
        == DECISION_THRESHOLD
    )