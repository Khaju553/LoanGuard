# LoanGuard

## Explainable Loan Default Risk Prediction System

LoanGuard is an end-to-end machine learning application designed to predict the probability of loan default and classify applicants into different risk categories.

The project combines machine learning, explainable AI, model validation, threshold optimization, PostgreSQL, monitoring, automated testing, and an interactive Streamlit dashboard into a single production-style workflow.

---

## Project Overview

LoanGuard predicts whether a loan applicant is likely to default based on financial, credit, employment, and loan-related information.

The system produces:

- Default probability
- Risk classification
- Loan risk decision
- Model explanation using SHAP
- Feature importance
- Threshold analysis
- Model validation metrics
- Prediction monitoring
- Model health monitoring

The project is designed to demonstrate the complete lifecycle of a machine learning application rather than only model training.

---

## Key Features

### 1. Machine Learning Prediction

LoanGuard uses an XGBoost classification pipeline to predict loan default probability.

The model processes:

- Loan information
- Interest rate
- Employment information
- Income
- Credit information
- Debt-to-income ratio
- Account information
- Public records
- Revolving credit information

---

### 2. Feature Engineering

Additional features are calculated from the raw applicant information.

Examples include:

- Loan-to-income ratio
- Open-account ratio
- Average FICO score

These features are generated consistently during prediction.

---

### 3. Model Tuning

The project includes hyperparameter tuning for the XGBoost model.

The tuned model is stored separately from the baseline model.

Model comparison results are generated to evaluate:

- ROC-AUC
- Accuracy
- Precision
- Recall
- F1-score
- Average Precision

---

### 4. Threshold Optimization

The project evaluates multiple classification thresholds instead of relying only on the default 0.50 threshold.

Thresholds evaluated include:

```text
0.20
0.25
0.30
0.35
0.40
0.45
0.50
0.55
0.60
0.65
0.70
0.75
0.80