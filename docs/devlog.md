## 2026-12-20 - Data exploration
Built: CSV to Parquet (ZSTD, article_id forced to VARCHAR to keep leading zeros), 6 EDA queries.
Numbers: 31.8M transactions, 1.36M customers, 104.5k articles, 2018-09-20 to 2020-09-22.
 Median 9 purchases/customer (p99 = 187). 9.7% bought once. Top 1% of articles = 18.6% of sales.
Surprise: one-time buyers and sales concentration are lower than I expected.
 Seasonal spikes in late June and late November. Last weekly bar is a partial week.
Decision: Parquet over CSV (size, read speed, types preserved).
Hypothesis to test: popularity over the last 1-2 weeks beats all-time popularity.
Next: time-based split + MAP@12 harness with tests.