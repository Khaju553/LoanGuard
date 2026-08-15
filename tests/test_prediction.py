import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prediction import (
    calculate_features,
    create_input_dataframe,
    classify_risk,
    make_decision,
    generate_prediction,
)


def test_feature_engineering():
    features = calculate_features(
        loan_amnt=15000,
        annual_inc=50000,
        open_acc=8,
        total_acc=20,
        fico_range_low=680,
        fico_range_high=684,
    )

    assert features["loan_income_ratio"] == 30.0
    assert features["open_account_ratio"] == 40.0
    assert features["fico_average"] == 682.0


def test_low_risk_classification():
    assert classify_risk(0.20) == "LOW"


def test_medium_risk_classification():
    assert classify_risk(0.50) == "MEDIUM"


def test_high_risk_classification():
    assert classify_risk(0.75) == "HIGH"


def test_threshold_logic():
    prediction, decision = make_decision(
        0.55,
        threshold=0.55,
    )

    assert prediction == 1
    assert decision == "HIGH RISK"


def test_threshold_below():
    prediction, decision = make_decision(
        0.54,
        threshold=0.55,
    )

    assert prediction == 0
    assert decision == "NO DEFAULT"


def test_input_dataframe():
    df = create_input_dataframe(
        loan_amnt=15000,
        term="36 months",
        int_rate=15.5,
        installment=520,
        grade="C",
        sub_grade="C3",
        emp_length="5 years",
        home_ownership="RENT",
        annual_inc=50000,
        verification_status="Verified",
        purpose="debt_consolidation",
        dti=20.5,
        delinq_2yrs=0,
        fico_range_low=680,
        fico_range_high=684,
        inq_last_6mths=1,
        open_acc=8,
        pub_rec=0,
        revol_bal=12000,
        revol_util=55.5,
        total_acc=20,
    )

    assert isinstance(df, pd.DataFrame)

    assert len(df) == 1

    assert df.loc[0, "loan_income_ratio"] == 30.0
    assert df.loc[0, "open_account_ratio"] == 40.0
    assert df.loc[0, "fico_average"] == 682.0


def test_model_prediction():
    import joblib

    pipeline = joblib.load(
        "model/xgb_loan_default_tuned_pipeline.pkl"
    )

    df = create_input_dataframe(
        loan_amnt=15000,
        term="36 months",
        int_rate=15.5,
        installment=520,
        grade="C",
        sub_grade="C3",
        emp_length="5 years",
        home_ownership="RENT",
        annual_inc=50000,
        verification_status="Verified",
        purpose="debt_consolidation",
        dti=20.5,
        delinq_2yrs=0,
        fico_range_low=680,
        fico_range_high=684,
        inq_last_6mths=1,
        open_acc=8,
        pub_rec=0,
        revol_bal=12000,
        revol_util=55.5,
        total_acc=20,
    )

    result = generate_prediction(
        pipeline,
        df,
        threshold=0.55,
    )

    assert 0 <= result["probability"] <= 1

    assert result["risk_level"] in {
        "LOW",
        "MEDIUM",
        "HIGH",
    }

    assert result["decision"] in {
        "NO DEFAULT",
        "HIGH RISK",
    }

    assert result["threshold"] == 0.55