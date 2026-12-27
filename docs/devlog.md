## 2026-12-20 - Data exploration
Built: CSV to Parquet (ZSTD, article_id forced to VARCHAR to keep leading zeros), 6 EDA queries.
Numbers: 31.8M transactions, 1.36M customers, 104.5k articles, 2018-09-20 to 2020-09-22.
 Median 9 purchases/customer (p99 = 187). 9.7% bought once. Top 1% of articles = 18.6% of sales.
Surprise: one-time buyers and sales concentration are lower than I expected.
 Seasonal spikes in late June and late November. Last weekly bar is a partial week.
Decision: Parquet over CSV (size, read speed, types preserved).
Hypothesis to test: popularity over the last 1-2 weeks beats all-time popularity.
Next: time-based split + MAP@12 harness with tests.

## 2026-12-21 - Eval harness and popularity baselines
Built: time-split ground truth, MAP@12 (6 tests passing), popularity baselines.
Numbers: 68,984 validation customers. MAP@12: 7d 0.00875, 14d 0.00710, 28d 0.00548, all-time 0.00290.
Result: hypothesis confirmed. Recent popularity beats all-time by ~3x.
Surprise: notebook imports failed because the working directory was notebooks/, not the repo root.
Decision: same top-12 for everyone is the bar. Window chosen on the validation week, so for the ranker
I will tune on an earlier week. Windows of 1 to 7 days scored within noise of each other (0.0088 to 0.0098). I chose 7 days for stability rather than the single best score, to avoid overfitting to the validation week.
Next: repurchase baseline (each customer's own past purchases), padded with 7-day popularity.


## 2026-12-27 - Candidates and LightGBM ranker
Built: repurchase, co-purchase and popularity candidates; LambdaRank model (src/ranker.py).
Numbers: MAP@12 popularity 0.00875, repurchase+popularity 0.02465, ranker 0.03422. Candidate recall 0.1035.
Decision: fixed hyperparameters, no tuning, so the validation week is scored without selection.
Next: raise candidate recall.
