"""build_week must only learn from transactions before the cutoff."""

from datetime import date, timedelta

import duckdb
import pandas as pd

from src.ranker import FEATURES, build_week

CUTOFF = date(2020, 9, 16)
KEYS = ["customer_id", "article_id"]


def day(offset: int) -> date:
    return CUTOFF + timedelta(days=offset)


HISTORY = [
    # three customers share a and b, enough for a co-purchase pair
    (day(-10), "u1", "a", 0.01),
    (day(-3), "u2", "a", 0.02),
    (day(-2), "u2", "b", 0.03),
    (day(-9), "u3", "a", 0.01),
    (day(-8), "u3", "b", 0.03),
    (day(-5), "u4", "a", 0.02),
    (day(-4), "u4", "b", 0.04),
    (day(-1), "u4", "c", 0.05),
]
# purchases in the label week, so these customers get rows
LABEL_WEEK = [(day(0), "u1", "b", 0.03), (day(2), "u2", "c", 0.05)]
# extreme extra purchases on the cutoff and later: none may reach a feature
FUTURE = (
    [(day(0), "u1", "a", 9.0)] * 5
    + [(day(0), "u1", "c", 9.0), (day(1), "u2", "d", 9.0)]
    + [(day(6), f"new{i}", item, 9.0) for i in range(5) for item in "acd"]
    + [(day(30), "u1", "d", 9.0)] * 5
)


def build(transactions: list) -> pd.DataFrame:
    con = duckdb.connect()
    tx = pd.DataFrame(transactions, columns=["t_dat", *KEYS, "price"])
    con.execute("CREATE TABLE tx AS SELECT CAST(t_dat AS DATE) AS t_dat, "
                "customer_id, article_id, price FROM tx")
    con.execute("""
        CREATE TABLE art AS
        SELECT article_id, 1 AS product_type_no, 2 AS department_no,
               3 AS index_group_no, '09' AS colour_group_code
        FROM (VALUES ('a'), ('b'), ('c'), ('d')) t(article_id)
    """)
    customers = sorted({row[1] for row in transactions})
    cust = pd.DataFrame({"customer_id": customers, "age": 30})
    con.execute("CREATE TABLE cust AS SELECT * FROM cust")
    return build_week(con, str(CUTOFF))


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for the customers present in both runs (labels excluded)."""
    df = df[df["customer_id"].isin(["u1", "u2"])]
    return df[KEYS + FEATURES].sort_values(KEYS).reset_index(drop=True)


def test_purchases_from_cutoff_on_do_not_change_candidates_or_features():
    before = build(HISTORY + LABEL_WEEK)
    after = build(HISTORY + LABEL_WEEK + FUTURE)

    # the data exercises all three candidate sources
    assert before[["rep_rank", "pop_rank", "co_score"]].notna().any().all()
    # the extra purchases really were read: they show up as labels
    assert after["label"].sum() > before["label"].sum()

    pd.testing.assert_frame_equal(
        features(before), features(after), check_dtype=False  # nulls change int types
    )
