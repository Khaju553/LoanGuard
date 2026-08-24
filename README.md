# LoanGuard

## Explainable Loan Default Risk Prediction & Monitoring System

LoanGuard is an end-to-end machine learning project for estimating the probability of loan default and classifying applicants by credit risk.

The project demonstrates the complete lifecycle of a production-style machine learning system, including data preprocessing, feature engineering, PostgreSQL integration, XGBoost model training, hyperparameter tuning, threshold optimization, model validation, SHAP explainability, Streamlit-based prediction, prediction logging, monitoring, and automated testing.

---

# Project Overview

LoanGuard evaluates applicant financial, credit, employment, and loan characteristics to estimate the probability that a borrower may default.

For each applicant, the application produces:

- Default probability
- Risk level
- Binary risk decision
- SHAP-based explanation
- Risk-increasing factors
- Risk-reducing factors
- Engineered financial ratios

Predictions are stored in PostgreSQL and later used for prediction analytics and model monitoring.

---

# End-to-End Architecture

```text
Raw Loan Dataset
        |
        v
preprocess_loan_data.py
        |
        v
dataset/clean_loans.csv
        |
        v
load_features_to_postgres.py
        |
        +--> loan_income_ratio
        +--> open_account_ratio
        +--> fico_average
        |
        v
PostgreSQL
loan_features
        |
        +----------------------+
        |                      |
        v                      v
train_model.py            tune_model.py
        |                      |
        v                      v
Baseline XGBoost        Tuned XGBoost
        |                      |
        +----------+-----------+
                   |
                   v
        compare/compare_models.py
                   |
                   v
        Threshold Optimization
                   |
                   v
        Production Model
        Threshold = 0.55
                   |
        +----------+-----------+
        |                      |
        v                      v
   Streamlit UI          SHAP Explainability
        |                      |
        +----------+-----------+
                   |
                   v
             PostgreSQL
          loan_predictions
                   |
                   v
        Prediction Monitoring
                   |
                   v
monitoring/monitor_predictions.py