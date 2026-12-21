from src.eval import TRANSACTIONS, VAL_START


def popularity(con, days: int, end: str = VAL_START, k: int = 12) -> list:
    """Top-k articles sold in the `days` days BEFORE `end`.
    The window stops at `end`, so the validation week is never included."""
    rows = con.sql(f"""
        SELECT article_id
        FROM read_parquet('{TRANSACTIONS}')
        WHERE t_dat >= DATE '{end}' - INTERVAL {days} DAY
          AND t_dat <  DATE '{end}'
        GROUP BY article_id
        ORDER BY count(*) DESC
        LIMIT {k}
    """).fetchall()
    return [r[0] for r in rows]