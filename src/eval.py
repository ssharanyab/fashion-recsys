"""Evaluation harness: time-based split and MAP@12.

Validation window = the last 7 days of the dataset (2020-09-16 to 2020-09-22).
Anything that learns from data (popularity, co-purchase, models) must only use
transactions BEFORE VAL_START, otherwise the score is leaked and meaningless.
"""

import duckdb

VAL_START = "2020-09-16"
TRANSACTIONS = "data/processed/transactions.parquet"


def apk(actual: list, predicted: list, k: int = 12) -> float:
    """Average precision at k for one customer.

    actual:    articles the customer really bought in the validation week
    predicted: our ranked recommendations, best first
    Duplicate predictions only count once.
    """
    actual_set = set(actual)
    if not actual_set:
        return 0.0

    hits = 0
    score = 0.0
    seen = set()
    for rank, item in enumerate(predicted[:k], start=1):
        if item in actual_set and item not in seen:
            hits += 1
            score += hits / rank  # precision at this rank, added only on a hit
        seen.add(item)

    # Divide by the best possible number of hits so a perfect list scores 1.0
    return score / min(len(actual_set), k)


def mapk(truth: dict, preds: dict, k: int = 12) -> float:
    """Mean AP@k over every customer in `truth`.

    Customers missing from `preds` score 0 (we recommended nothing for them).
    """
    if not truth:
        return 0.0
    total = sum(apk(items, preds.get(cust, []), k) for cust, items in truth.items())
    return total / len(truth)


def load_ground_truth(
    con: duckdb.DuckDBPyConnection, val_start: str = VAL_START
) -> dict:
    """{customer_id: [article_id, ...]} for purchases on/after val_start."""
    rows = con.sql(f"""
        SELECT customer_id, list(DISTINCT article_id)
        FROM read_parquet('{TRANSACTIONS}')
        WHERE t_dat >= DATE '{val_start}'
        GROUP BY 1
    """).fetchall()
    return dict(rows)