from pathlib import Path
import duckdb

RAW = Path("data/raw")
PROC = Path("data/processed")

def csv_to_parquet():
    PROC.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""
        COPY(
            SELECT
                CAST(t_dat AS DATE)        AS t_dat,
                customer_id,
                article_id,
                price,
                sales_channel_id
            FROM read_csv('{RAW}/transactions_train.csv',
                          types={{'article_id': 'VARCHAR', 'customer_id': 'VARCHAR'}})
        ) TO '{PROC}/transactions.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    for name in ("articles", "customers"):
        con.execute(f"""
            COPY (SELECT * FROM read_csv('{RAW}/articles.csv',
                                     types={{'article_id': 'VARCHAR'}}))
            TO '{PROC}/articles.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
        """) if name == "articles" else   con.execute(f"""
            COPY (SELECT * FROM read_csv('{RAW}/customers.csv'))
            TO '{PROC}/customers.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
if __name__ == "__main__":
    csv_to_parquet()