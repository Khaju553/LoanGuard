import pandas as pd


def calculate_features(
    loan_amnt,
    annual_inc,
    open_acc,
    total_acc,
    fico_range_low,
    fico_range_high,
):
    """
    Calculate engineered features used by the model.
    """

    loan_income_ratio = (
        loan_amnt / annual_inc * 100
        if annual_inc > 0
        else 0
    )

    open_account_ratio = (
        open_acc / total_acc * 100
        if total_acc > 0
        else 0
    )

    fico_average = (
        fico_range_low + fico_range_high
    ) / 2

    return {
        "loan_income_ratio": loan_income_ratio,
        "open_account_ratio": open_account_ratio,
        "fico_average": fico_average,
    }


def create_input_dataframe(
    loan_amnt,
    term,
    int_rate,
    installment,
    grade,
    sub_grade,
    emp_length,
    home_ownership,
    annual_inc,
    verification_status,
    purpose,
    dti,
    delinq_2yrs,
    fico_range_low,
    fico_range_high,
    inq_last_6mths,
    open_acc,
    pub_rec,
    revol_bal,
    revol_util,
    total_acc,
):
    """
    Create the exact input DataFrame expected by the model.
    """

    features = calculate_features(
        loan_amnt=loan_amnt,
        annual_inc=annual_inc,
        open_acc=open_acc,
        total_acc=total_acc,
        fico_range_low=fico_range_low,
        fico_range_high=fico_range_high,
    )

    input_data = pd.DataFrame(
        [
            {
                "loan_amnt": loan_amnt,
                "term": term,
                "int_rate": int_rate,
                "installment": installment,
                "grade": grade,
                "sub_grade": sub_grade,
                "emp_length": emp_length,
                "home_ownership": home_ownership,
                "annual_inc": annual_inc,
                "verification_status": verification_status,
                "purpose": purpose,
                "dti": dti,
                "delinq_2yrs": delinq_2yrs,
                "fico_range_low": fico_range_low,
                "fico_range_high": fico_range_high,
                "inq_last_6mths": inq_last_6mths,
                "open_acc": open_acc,
                "pub_rec": pub_rec,
                "revol_bal": revol_bal,
                "revol_util": revol_util,
                "total_acc": total_acc,
                "loan_income_ratio": features[
                    "loan_income_ratio"
                ],
                "open_account_ratio": features[
                    "open_account_ratio"
                ],
                "fico_average": features[
                    "fico_average"
                ],
            }
        ]
    )

    return input_data


def classify_risk(probability):
    """
    Convert default probability into a risk category.
    """

    if probability < 0.30:
        return "LOW"

    elif probability < 0.60:
        return "MEDIUM"

    else:
        return "HIGH"


def make_decision(probability, threshold=0.55):
    """
    Convert probability into a binary loan-risk decision.
    """

    prediction = int(
        probability >= threshold
    )

    decision = (
        "HIGH RISK"
        if prediction == 1
        else "NO DEFAULT"
    )

    return prediction, decision


def generate_prediction(
    pipeline,
    input_data,
    threshold=0.55,
):
    """
    Generate the complete model prediction.
    """

    probability = pipeline.predict_proba(
        input_data
    )[0][1]

    prediction, decision = make_decision(
        probability,
        threshold,
    )

    risk_level = classify_risk(
        probability
    )

    return {
        "probability": float(probability),
        "prediction": prediction,
        "risk_level": risk_level,
        "decision": decision,
        "threshold": threshold,
    }