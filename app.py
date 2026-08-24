import os

import joblib
import pandas as pd
import streamlit as st

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from explain.shap_prediction import explain_prediction


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="💳",
    layout="wide",
)


# ============================================================
# 2. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# 3. DATABASE CONNECTION
# ============================================================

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
# 4. MODEL CONFIGURATION
# ============================================================

MODEL_PATH = "model/xgb_loan_default_tuned_pipeline.pkl"

MODEL_VERSION = "XGBoost Tuned v1.0"

DECISION_THRESHOLD = 0.55

ROC_AUC = 0.7447

AVERAGE_PRECISION = 0.4288

BEST_F1 = 0.4628


# ============================================================
# 5. LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


pipeline = load_model()


# ============================================================
# 6. PAGE TITLE
# ============================================================

st.title("Loan Default Prediction System")

st.write(
    "Enter applicant information below to estimate the probability "
    "of loan default."
)


# ============================================================
# 7. MODEL INFORMATION
# ============================================================

with st.expander("Model Information", expanded=True):

    model_col1, model_col2, model_col3, model_col4, model_col5 = (
        st.columns(5)
    )

    with model_col1:

        st.metric(
            "Model",
            MODEL_VERSION,
        )

    with model_col2:

        st.metric(
            "ROC-AUC",
            f"{ROC_AUC:.4f}",
        )

    with model_col3:

        st.metric(
            "Average Precision",
            f"{AVERAGE_PRECISION:.4f}",
        )

    with model_col4:

        st.metric(
            "Best F1",
            f"{BEST_F1:.4f}",
        )

    with model_col5:

        st.metric(
            "Decision Threshold",
            f"{DECISION_THRESHOLD:.2f}",
        )


st.divider()


# ============================================================
# 8. APPLICANT INFORMATION
# ============================================================

st.subheader("Applicant Information")

col1, col2, col3 = st.columns(3)


# ============================================================
# COLUMN 1
# ============================================================

with col1:

    loan_amnt = st.number_input(
        "Loan Amount",
        min_value=0.0,
        value=15000.0,
        step=500.0,
    )

    term = st.selectbox(
        "Loan Term",
        [
            "36 months",
            "60 months",
        ],
    )

    int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        value=15.5,
        step=0.1,
    )

    installment = st.number_input(
        "Monthly Installment",
        min_value=0.0,
        value=520.0,
        step=10.0,
    )

    grade = st.selectbox(
        "Grade",
        [
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
        ],
        index=2,
    )

    sub_grade = st.selectbox(
        "Sub-Grade",
        [
            "A1",
            "A2",
            "A3",
            "A4",
            "A5",
            "B1",
            "B2",
            "B3",
            "B4",
            "B5",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "D1",
            "D2",
            "D3",
            "D4",
            "D5",
            "E1",
            "E2",
            "E3",
            "E4",
            "E5",
            "F1",
            "F2",
            "F3",
            "F4",
            "F5",
            "G1",
            "G2",
            "G3",
            "G4",
            "G5",
        ],
        index=12,
    )


# ============================================================
# COLUMN 2
# ============================================================

with col2:

    emp_length = st.selectbox(
        "Employment Length",
        [
            "< 1 year",
            "1 year",
            "2 years",
            "3 years",
            "4 years",
            "5 years",
            "6 years",
            "7 years",
            "8 years",
            "9 years",
            "10+ years",
            "Unknown",
        ],
        index=5,
    )

    home_ownership = st.selectbox(
        "Home Ownership",
        [
            "RENT",
            "MORTGAGE",
            "OWN",
            "OTHER",
        ],
    )

    annual_inc = st.number_input(
        "Annual Income",
        min_value=0.0,
        value=50000.0,
        step=1000.0,
    )

    verification_status = st.selectbox(
        "Verification Status",
        [
            "Verified",
            "Source Verified",
            "Not Verified",
        ],
    )

    purpose = st.selectbox(
        "Loan Purpose",
        [
            "debt_consolidation",
            "credit_card",
            "home_improvement",
            "major_purchase",
            "small_business",
            "car",
            "medical",
            "moving",
            "vacation",
            "house",
            "wedding",
            "other",
        ],
    )

    dti = st.number_input(
        "Debt-to-Income Ratio",
        min_value=0.0,
        value=20.5,
        step=0.1,
    )


# ============================================================
# COLUMN 3
# ============================================================

with col3:

    delinq_2yrs = st.number_input(
        "Delinquencies in Last 2 Years",
        min_value=0,
        value=0,
        step=1,
    )

    fico_range_low = st.number_input(
        "FICO Range Low",
        min_value=300.0,
        max_value=850.0,
        value=680.0,
        step=1.0,
    )

    fico_range_high = st.number_input(
        "FICO Range High",
        min_value=300.0,
        max_value=850.0,
        value=684.0,
        step=1.0,
    )

    inq_last_6mths = st.number_input(
        "Credit Inquiries in Last 6 Months",
        min_value=0,
        value=1,
        step=1,
    )

    open_acc = st.number_input(
        "Open Accounts",
        min_value=0,
        value=8,
        step=1,
    )

    pub_rec = st.number_input(
        "Public Records",
        min_value=0,
        value=0,
        step=1,
    )

    revol_bal = st.number_input(
        "Revolving Balance",
        min_value=0.0,
        value=12000.0,
        step=500.0,
    )

    revol_util = st.number_input(
        "Revolving Utilization (%)",
        min_value=0.0,
        max_value=100.0,
        value=55.5,
        step=0.1,
    )

    total_acc = st.number_input(
        "Total Credit Accounts",
        min_value=0,
        value=20,
        step=1,
    )


# ============================================================
# 9. FEATURE ENGINEERING
# ============================================================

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


# ============================================================
# 10. CREATE MODEL INPUT
# ============================================================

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
            "loan_income_ratio": loan_income_ratio,
            "open_account_ratio": open_account_ratio,
            "fico_average": fico_average,
        }
    ]
)


# ============================================================
# 11. PREDICTION
# ============================================================

st.divider()

predict_button = st.button(
    "Predict Loan Risk",
    type="primary",
    width="stretch",
)


if predict_button:

    # ========================================================
    # 11.1 MODEL PREDICTION
    # ========================================================

    probability = float(
        pipeline.predict_proba(
            input_data
        )[0][1]
    )

    prediction = int(
        probability >= DECISION_THRESHOLD
    )


    # ========================================================
    # 11.2 RISK LEVEL
    # ========================================================

    if probability < 0.30:

        risk_level = "LOW"

    elif probability < 0.60:

        risk_level = "MEDIUM"

    else:

        risk_level = "HIGH"


    # ========================================================
    # 11.3 DECISION
    # ========================================================

    decision = (
        "HIGH RISK"
        if prediction == 1
        else "NO DEFAULT"
    )


    # ========================================================
    # 11.4 SHAP EXPLANATION
    # ========================================================

    try:

        shap_explanation = explain_prediction(
            pipeline=pipeline,
            input_data=input_data,
            top_n=5,
        )

        shap_available = True

    except Exception as error:

        shap_explanation = None
        shap_available = False

        st.warning(
            f"Prediction was successful, but SHAP explanation "
            f"could not be generated: {error}"
        )


    # ========================================================
    # 11.5 SAVE PREDICTION TO POSTGRESQL
    # ========================================================

    insert_query = text(
        """
        INSERT INTO loan_predictions (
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
            fico_average,
            inq_last_6mths,
            open_acc,
            pub_rec,
            revol_bal,
            revol_util,
            total_acc,
            loan_income_ratio,
            open_account_ratio,
            default_probability,
            risk_level,
            decision,
            model_version,
            threshold
        )
        VALUES (
            :loan_amnt,
            :term,
            :int_rate,
            :installment,
            :grade,
            :sub_grade,
            :emp_length,
            :home_ownership,
            :annual_inc,
            :verification_status,
            :purpose,
            :dti,
            :delinq_2yrs,
            :fico_range_low,
            :fico_range_high,
            :fico_average,
            :inq_last_6mths,
            :open_acc,
            :pub_rec,
            :revol_bal,
            :revol_util,
            :total_acc,
            :loan_income_ratio,
            :open_account_ratio,
            :default_probability,
            :risk_level,
            :decision,
            :model_version,
            :threshold
        )
        """
    )


    try:

        with engine.begin() as connection:

            connection.execute(
                insert_query,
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
                    "fico_average": fico_average,
                    "inq_last_6mths": inq_last_6mths,
                    "open_acc": open_acc,
                    "pub_rec": pub_rec,
                    "revol_bal": revol_bal,
                    "revol_util": revol_util,
                    "total_acc": total_acc,
                    "loan_income_ratio": loan_income_ratio,
                    "open_account_ratio": open_account_ratio,
                    "default_probability": probability,
                    "risk_level": risk_level,
                    "decision": decision,
                    "model_version": MODEL_VERSION,
                    "threshold": DECISION_THRESHOLD,
                },
            )

        st.success(
            "Prediction saved successfully to PostgreSQL."
        )

    except Exception as error:

        st.error(
            "Prediction was generated, but database logging "
            f"failed: {error}"
        )


    # ========================================================
    # 12. DISPLAY PREDICTION
    # ========================================================

    st.subheader("Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Default Probability",
            f"{probability:.2%}",
        )

    with result_col2:

        st.metric(
            "Risk Level",
            risk_level,
        )

    with result_col3:

        st.metric(
            "Decision",
            decision,
        )


    # ========================================================
    # 13. SHAP EXPLANATION
    # ========================================================

    if shap_available:

        st.divider()

        st.subheader(
            "Why did the model make this prediction?"
        )

        st.write(
            "SHAP explains which applicant characteristics "
            "pushed the prediction toward or away from loan default."
        )


        shap_col1, shap_col2 = st.columns(2)


        # ====================================================
        # 13.1 RISK-INCREASING FACTORS
        # ====================================================

        with shap_col1:

            st.markdown(
                "### Risk-Increasing Factors"
            )

            risk_increasing = (
                shap_explanation[
                    "risk_increasing"
                ]
            )

            if not risk_increasing.empty:

                display_increasing = (
                    risk_increasing[
                        [
                            "feature_name",
                            "shap_value",
                        ]
                    ]
                    .copy()
                )

                display_increasing[
                    "SHAP Impact"
                ] = (
                    display_increasing[
                        "shap_value"
                    ]
                    .map(
                        lambda x: f"+{x:.4f}"
                    )
                )

                display_increasing = (
                    display_increasing
                    .drop(
                        columns=[
                            "shap_value"
                        ]
                    )
                    .rename(
                        columns={
                            "feature_name": "Feature",
                        }
                    )
                )

                st.dataframe(
                    display_increasing[
                        [
                            "Feature",
                            "SHAP Impact",
                        ]
                    ],
                    hide_index=True,
                    width="stretch",
                )

            else:

                st.info(
                    "No significant risk-increasing "
                    "factors found."
                )


        # ====================================================
        # 13.2 RISK-REDUCING FACTORS
        # ====================================================

        with shap_col2:

            st.markdown(
                "### Risk-Reducing Factors"
            )

            risk_reducing = (
                shap_explanation[
                    "risk_reducing"
                ]
            )

            if not risk_reducing.empty:

                display_reducing = (
                    risk_reducing[
                        [
                            "feature_name",
                            "shap_value",
                        ]
                    ]
                    .copy()
                )

                display_reducing[
                    "SHAP Impact"
                ] = (
                    display_reducing[
                        "shap_value"
                    ]
                    .map(
                        lambda x: f"{x:.4f}"
                    )
                )

                display_reducing = (
                    display_reducing
                    .drop(
                        columns=[
                            "shap_value"
                        ]
                    )
                    .rename(
                        columns={
                            "feature_name": "Feature",
                        }
                    )
                )

                st.dataframe(
                    display_reducing[
                        [
                            "Feature",
                            "SHAP Impact",
                        ]
                    ],
                    hide_index=True,
                    width="stretch",
                )

            else:

                st.info(
                    "No significant risk-reducing "
                    "factors found."
                )


    # ========================================================
    # 14. CALCULATED FEATURES
    # ========================================================

    st.divider()

    st.subheader("Calculated Features")

    feature_col1, feature_col2, feature_col3 = st.columns(3)

    with feature_col1:

        st.metric(
            "Loan-to-Income Ratio",
            f"{loan_income_ratio:.2f}%",
        )

    with feature_col2:

        st.metric(
            "Open Account Ratio",
            f"{open_account_ratio:.2f}%",
        )

    with feature_col3:

        st.metric(
            "Average FICO",
            f"{fico_average:.0f}",
        )


    # ========================================================
    # 15. MODEL INPUT
    # ========================================================

    with st.expander("View Model Input"):

        st.dataframe(
            input_data,
            width="stretch",
        )


# ============================================================
# 16. PREDICTION ANALYTICS
# ============================================================

st.divider()

st.header("Prediction Analytics")

st.write(
    "Historical predictions stored in PostgreSQL."
)


# ============================================================
# 17. LOAD PREDICTION HISTORY
# ============================================================

history_query = text(
    """
    SELECT
        prediction_id,
        created_at,
        loan_amnt,
        term,
        int_rate,
        grade,
        sub_grade,
        annual_inc,
        dti,
        fico_average,
        default_probability,
        risk_level,
        decision,
        model_version,
        threshold
    FROM loan_predictions
    ORDER BY created_at DESC
    """
)


try:

    history_df = pd.read_sql(
        history_query,
        engine,
    )

except Exception as error:

    st.error(
        f"Could not load prediction history: {error}"
    )

    history_df = pd.DataFrame()


# ============================================================
# 18. ANALYTICS METRICS
# ============================================================

if not history_df.empty:

    total_predictions = len(
        history_df
    )

    high_risk_count = (
        history_df["risk_level"]
        .eq("HIGH")
        .sum()
    )

    medium_risk_count = (
        history_df["risk_level"]
        .eq("MEDIUM")
        .sum()
    )

    low_risk_count = (
        history_df["risk_level"]
        .eq("LOW")
        .sum()
    )

    average_probability = (
        history_df[
            "default_probability"
        ]
        .mean()
    )


    metric1, metric2, metric3, metric4, metric5 = (
        st.columns(5)
    )


    with metric1:

        st.metric(
            "Total Predictions",
            total_predictions,
        )


    with metric2:

        st.metric(
            "High Risk",
            high_risk_count,
        )


    with metric3:

        st.metric(
            "Medium Risk",
            medium_risk_count,
        )


    with metric4:

        st.metric(
            "Low Risk",
            low_risk_count,
        )


    with metric5:

        st.metric(
            "Avg Default Probability",
            f"{average_probability:.2%}",
        )


    # ========================================================
    # 19. RISK DISTRIBUTION
    # ========================================================

    st.subheader("Risk Distribution")

    risk_counts = (
        history_df["risk_level"]
        .value_counts()
        .reindex(
            [
                "LOW",
                "MEDIUM",
                "HIGH",
            ],
            fill_value=0,
        )
    )


    chart_col1, chart_col2 = st.columns(2)


    with chart_col1:

        st.bar_chart(
            risk_counts
        )


    with chart_col2:

        risk_display = pd.DataFrame(
            {
                "Risk Level": risk_counts.index,
                "Count": risk_counts.values,
            }
        )

        st.dataframe(
            risk_display,
            hide_index=True,
            width="stretch",
        )


    # ========================================================
    # 20. DEFAULT PROBABILITY DISTRIBUTION
    # ========================================================

    st.subheader(
        "Default Probability Distribution"
    )

    probability_chart = (
        history_df[
            "default_probability"
        ]
        .round(4)
        .value_counts()
        .sort_index()
    )

    st.line_chart(
        probability_chart
    )


    # ========================================================
    # 21. PREDICTION HISTORY
    # ========================================================

    st.subheader(
        "Prediction History"
    )

    display_df = history_df.copy()


    display_df["created_at"] = (
        pd.to_datetime(
            display_df["created_at"]
        )
        .dt.strftime(
            "%Y-%m-%d %H:%M"
        )
    )


    display_df[
        "default_probability"
    ] = (
        display_df[
            "default_probability"
        ]
        .map(
            lambda x: f"{x:.2%}"
        )
    )


    display_df["loan_amnt"] = (
        display_df[
            "loan_amnt"
        ]
        .map(
            lambda x: f"${x:,.2f}"
        )
    )


    display_df["annual_inc"] = (
        display_df[
            "annual_inc"
        ]
        .map(
            lambda x: f"${x:,.2f}"
        )
    )


    display_df = display_df.rename(
        columns={
            "prediction_id": "ID",
            "created_at": "Created At",
            "loan_amnt": "Loan Amount",
            "term": "Term",
            "int_rate": "Interest Rate",
            "grade": "Grade",
            "sub_grade": "Sub-Grade",
            "annual_inc": "Annual Income",
            "dti": "DTI",
            "fico_average": "Average FICO",
            "default_probability": "Default Probability",
            "risk_level": "Risk Level",
            "decision": "Decision",
            "model_version": "Model Version",
            "threshold": "Threshold",
        }
    )


    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
    )


    # ========================================================
    # 22. DOWNLOAD HISTORY
    # ========================================================

    csv_data = (
        history_df
        .to_csv(index=False)
        .encode("utf-8")
    )


    st.download_button(
        label="Download Prediction History CSV",
        data=csv_data,
        file_name="loan_prediction_history.csv",
        mime="text/csv",
        width="stretch",
    )


else:

    st.info(
        "No prediction history is available yet."
    )


# ============================================================
# 23. MODEL PERFORMANCE
# ============================================================

st.divider()

st.header("Model Performance")

st.write(
    "Evaluation results for the selected XGBoost model "
    "and comparison with the baseline model."
)


# ============================================================
# 23.1 LOAD MODEL COMPARISON RESULTS
# ============================================================

comparison_summary_path = (
    "model/model_comparison_summary.csv"
)

comparison_results_path = (
    "model/model_comparison.csv"
)

threshold_analysis_path = (
    "model/threshold_analysis.csv"
)

feature_importance_path = (
    "model/feature_importance.csv"
)


try:

    comparison_summary_df = pd.read_csv(
        comparison_summary_path
    )

    comparison_results_df = pd.read_csv(
        comparison_results_path
    )

    threshold_analysis_df = pd.read_csv(
        threshold_analysis_path
    )

    feature_importance_df = pd.read_csv(
        feature_importance_path
    )

except Exception as error:

    st.error(
        f"Could not load model performance files: {error}"
    )

    comparison_summary_df = pd.DataFrame()
    comparison_results_df = pd.DataFrame()
    threshold_analysis_df = pd.DataFrame()
    feature_importance_df = pd.DataFrame()


# ============================================================
# 23.2 MODEL PERFORMANCE METRICS
# ============================================================

if not comparison_summary_df.empty:

    tuned_rows = comparison_summary_df[
        comparison_summary_df["model"] == "tuned"
    ]

    baseline_rows = comparison_summary_df[
        comparison_summary_df["model"] == "baseline"
    ]


    if not tuned_rows.empty:

        tuned_row = tuned_rows.iloc[0]


        performance_col1, performance_col2, performance_col3, performance_col4 = (
            st.columns(4)
        )


        with performance_col1:

            st.metric(
                "ROC-AUC",
                f"{tuned_row['roc_auc']:.4f}",
            )


        with performance_col2:

            st.metric(
                "Average Precision",
                f"{tuned_row['average_precision']:.4f}",
            )


        with performance_col3:

            st.metric(
                "Best F1",
                f"{tuned_row['best_f1']:.4f}",
            )


        with performance_col4:

            st.metric(
                "Best Threshold",
                f"{tuned_row['best_threshold']:.2f}",
            )


        # ====================================================
        # 23.3 PERFORMANCE AT SELECTED THRESHOLD
        # ====================================================

        st.subheader(
            "Performance at Selected Threshold"
        )

        selected_threshold = tuned_row[
            "best_threshold"
        ]


        tuned_threshold_rows = comparison_results_df[
            (comparison_results_df["model"] == "tuned")
            &
            (
                comparison_results_df["threshold"]
                == selected_threshold
            )
        ]


        if not tuned_threshold_rows.empty:

            selected_result = (
                tuned_threshold_rows.iloc[0]
            )


            metric_col1, metric_col2, metric_col3, metric_col4 = (
                st.columns(4)
            )


            with metric_col1:

                st.metric(
                    "Precision",
                    f"{selected_result['precision']:.4f}",
                )


            with metric_col2:

                st.metric(
                    "Recall",
                    f"{selected_result['recall']:.4f}",
                )


            with metric_col3:

                st.metric(
                    "False Positives",
                    int(
                        selected_result[
                            "false_positives"
                        ]
                    ),
                )


            with metric_col4:

                st.metric(
                    "False Negatives",
                    int(
                        selected_result[
                            "false_negatives"
                        ]
                    ),
                )


        # ====================================================
        # 23.4 BASELINE VS TUNED
        # ====================================================

        st.subheader(
            "Baseline vs Tuned Model"
        )


        if not baseline_rows.empty:

            baseline_row = baseline_rows.iloc[0]


            comparison_display = pd.DataFrame(
                {
                    "Metric": [
                        "ROC-AUC",
                        "Average Precision",
                        "Best F1",
                        "Best Threshold",
                        "Best Precision",
                        "Best Recall",
                    ],
                    "Baseline": [
                        baseline_row["roc_auc"],
                        baseline_row[
                            "average_precision"
                        ],
                        baseline_row["best_f1"],
                        baseline_row[
                            "best_threshold"
                        ],
                        baseline_row[
                            "best_precision"
                        ],
                        baseline_row[
                            "best_recall"
                        ],
                    ],
                    "Tuned": [
                        tuned_row["roc_auc"],
                        tuned_row[
                            "average_precision"
                        ],
                        tuned_row["best_f1"],
                        tuned_row[
                            "best_threshold"
                        ],
                        tuned_row[
                            "best_precision"
                        ],
                        tuned_row[
                            "best_recall"
                        ],
                    ],
                }
            )


            st.dataframe(
                comparison_display,
                hide_index=True,
                width="stretch",
            )


        # ====================================================
        # 23.5 THRESHOLD ANALYSIS
        # ====================================================

        st.subheader(
            "Threshold Analysis"
        )

        st.write(
            "The decision threshold controls the trade-off "
            "between identifying potential defaults and "
            "reducing false positive classifications."
        )


        if not comparison_results_df.empty:

            tuned_threshold_df = (
                comparison_results_df[
                    comparison_results_df["model"]
                    == "tuned"
                ]
                .copy()
            )


            if not tuned_threshold_df.empty:

                threshold_chart_df = (
                    tuned_threshold_df[
                        [
                            "threshold",
                            "precision",
                            "recall",
                            "f1",
                        ]
                    ]
                    .set_index("threshold")
                )


                st.line_chart(
                    threshold_chart_df
                )


                threshold_display = (
                    tuned_threshold_df[
                        [
                            "threshold",
                            "precision",
                            "recall",
                            "f1",
                            "false_positives",
                            "false_negatives",
                        ]
                    ]
                    .copy()
                )


                threshold_display = (
                    threshold_display.rename(
                        columns={
                            "threshold": "Threshold",
                            "precision": "Precision",
                            "recall": "Recall",
                            "f1": "F1",
                            "false_positives":
                                "False Positives",
                            "false_negatives":
                                "False Negatives",
                        }
                    )
                )


                st.dataframe(
                    threshold_display,
                    hide_index=True,
                    width="stretch",
                )


        # ====================================================
        # 23.6 FEATURE IMPORTANCE
        # ====================================================

        st.subheader(
            "Top Model Features"
        )

        if not feature_importance_df.empty:

            top_features = (
                feature_importance_df
                .sort_values(
                    "importance",
                    ascending=False,
                )
                .head(15)
                .copy()
            )


            top_features_display = (
                top_features.rename(
                    columns={
                        "feature": "Feature",
                        "importance": "Importance",
                    }
                )
            )


            feature_col1, feature_col2 = (
                st.columns(2)
            )


            with feature_col1:

                st.dataframe(
                    top_features_display,
                    hide_index=True,
                    width="stretch",
                )


            with feature_col2:

                feature_chart_df = (
                    top_features
                    .set_index("feature")[
                        ["importance"]
                    ]
                    .sort_values(
                        "importance",
                        ascending=True,
                    )
                )


                st.bar_chart(
                    feature_chart_df
                )


        # ====================================================
        # 23.7 MODEL INTERPRETATION
        # ====================================================

        st.subheader(
            "Model Interpretation"
        )

        st.info(
            f"The tuned XGBoost model achieved a ROC-AUC of "
            f"{tuned_row['roc_auc']:.4f} and an Average Precision "
            f"of {tuned_row['average_precision']:.4f}. "
            f"The selected decision threshold is "
            f"{tuned_row['best_threshold']:.2f}, where the model "
            f"achieves its best F1 score of "
            f"{tuned_row['best_f1']:.4f}."
        )


# ============================================================
# 24. FOOTER
# ============================================================

st.divider()

st.caption(
    f"Model: {MODEL_VERSION} | "
    f"Decision Threshold: {DECISION_THRESHOLD}"
)