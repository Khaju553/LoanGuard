def classify_risk(probability):
    """
    Convert default probability into a risk level.
    """

    if probability < 0.30:
        return "LOW"

    elif probability < 0.60:
        return "MEDIUM"

    else:
        return "HIGH"


def make_decision(probability, threshold=0.55):
    """
    Convert default probability into a binary
    loan-risk decision using the production threshold.
    """

    if probability >= threshold:
        return "HIGH RISK"

    return "NO DEFAULT"


def test_low_risk_probability():
    assert classify_risk(0.20) == "LOW"


def test_medium_risk_probability():
    assert classify_risk(0.45) == "MEDIUM"


def test_high_risk_probability():
    assert classify_risk(0.75) == "HIGH"


def test_threshold_below_055():
    assert make_decision(0.54) == "NO DEFAULT"


def test_threshold_at_055():
    assert make_decision(0.55) == "HIGH RISK"


def test_threshold_above_055():
    assert make_decision(0.75) == "HIGH RISK"


def test_custom_threshold():
    assert make_decision(0.60, threshold=0.65) == "NO DEFAULT"