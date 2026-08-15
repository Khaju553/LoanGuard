import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


load_dotenv()


def get_database_engine():
    db_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        database=os.getenv("DB_NAME"),
    )

    return create_engine(db_url)


def test_database_connection():
    """
    Verify that Python can connect to PostgreSQL.
    """

    engine = get_database_engine()

    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        value = result.scalar()

    assert value == 1


def test_loan_predictions_table_exists():
    """
    Verify that the loan_predictions table exists.
    """

    engine = get_database_engine()

    query = """
        SELECT COUNT(*)
        FROM information_schema.tables
        WHERE table_schema = 'public'
        AND table_name = 'loan_predictions'
    """

    with engine.connect() as connection:
        result = connection.execute(text(query))
        count = result.scalar()

    assert count == 1


def test_loan_predictions_has_required_columns():
    """
    Verify that the prediction table contains the
    columns required by the application.
    """

    engine = get_database_engine()

    query = """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
        AND table_name = 'loan_predictions'
    """

    with engine.connect() as connection:
        result = connection.execute(text(query))
        columns = {row[0] for row in result}

    required_columns = {
        "prediction_id",
        "created_at",
        "loan_amnt",
        "default_probability",
        "risk_level",
        "decision",
        "model_version",
        "threshold",
        "actual_default",
    }

    missing_columns = required_columns - columns

    assert not missing_columns, (
        f"Missing database columns: {missing_columns}"
    )


def test_loan_predictions_can_be_read():
    """
    Verify that the loan_predictions table can be queried.
    """

    engine = get_database_engine()

    query = """
        SELECT
            prediction_id,
            default_probability,
            risk_level,
            decision,
            model_version,
            threshold,
            actual_default
        FROM loan_predictions
        LIMIT 5
    """

    df = pd.read_sql(query, engine)

    expected_columns = {
        "prediction_id",
        "default_probability",
        "risk_level",
        "decision",
        "model_version",
        "threshold",
        "actual_default",
    }

    assert expected_columns.issubset(df.columns)