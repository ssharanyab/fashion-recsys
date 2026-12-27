"""Two-stage recommender: candidate generation, then a LightGBM ranker.

For a week starting on `cutoff`, candidates and features use only transactions
BEFORE `cutoff`. Labels are the purchases in the 7 days from `cutoff`.
The model trains on earlier weeks and is scored once on the VAL_START week.

Run: uv run python -m src.ranker
"""

from datetime import date, timedelta

import duckdb
import lightgbm as lgb
import pandas as pd

from src.baseline import popularity
from src.eval import TRANSACTIONS, VAL_START, load_ground_truth, mapk

TRAIN_WEEKS = 3
ARTICLES = "data/processed/articles.parquet"
CUSTOMERS = "data/processed/customers.parquet"

FEATURES = [
    # which generator proposed the pair
    "rep_rank", "pop_rank", "co_score",
    # item
    "item_sales_1w", "item_sales_4w", "item_price", "item_age_days",
    "product_type_no", "department_no", "index_group_no", "colour",
    # customer
    "age", "user_purchases", "user_days_since", "user_price",
    # customer x item
    "ui_count", "ui_days_since", "price_diff", "age_diff",
]


def build_week(con, cutoff: str):
    """One row per (customer, candidate article), for customers who bought in
    the week from `cutoff`. Returns a DataFrame sorted by customer."""
    end = date.fromisoformat(cutoff) + timedelta(days=7)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE hist AS
        SELECT *, date_diff('day', t_dat, DATE '{cutoff}') AS ago
        FROM tx WHERE t_dat < DATE '{cutoff}';

        CREATE OR REPLACE TEMP TABLE labels AS
        SELECT DISTINCT customer_id, article_id FROM tx
        WHERE t_dat >= DATE '{cutoff}' AND t_dat < DATE '{end}';

        CREATE OR REPLACE TEMP TABLE users AS
        SELECT DISTINCT customer_id FROM labels;

        CREATE OR REPLACE TEMP TABLE item AS
        SELECT article_id,
               count(*) FILTER (ago <= 7)  AS item_sales_1w,
               count(*) FILTER (ago <= 28) AS item_sales_4w,
               avg(price) AS item_price,
               max(ago)   AS item_age_days,
               avg(c.age) AS buyer_age
        FROM hist LEFT JOIN cust c USING (customer_id)
        GROUP BY article_id;

        CREATE OR REPLACE TEMP TABLE user_stats AS
        SELECT customer_id, count(*) AS user_purchases,
               min(ago) AS user_days_since, avg(price) AS user_price
        FROM hist SEMI JOIN users USING (customer_id)
        GROUP BY customer_id;

        CREATE OR REPLACE TEMP TABLE ui AS
        SELECT customer_id, article_id,
               count(*) AS ui_count, min(ago) AS ui_days_since
        FROM hist SEMI JOIN users USING (customer_id)
        GROUP BY ALL;

        -- candidate source 1: the customer's 20 most recent articles
        CREATE OR REPLACE TEMP TABLE rep AS
        SELECT customer_id, article_id,
               row_number() OVER (PARTITION BY customer_id
                   ORDER BY ui_days_since, ui_count DESC, article_id) AS rep_rank
        FROM ui
        QUALIFY rep_rank <= 20;

        -- candidate source 2: last week's 24 best sellers
        CREATE OR REPLACE TEMP TABLE pop AS
        SELECT article_id,
               row_number() OVER (ORDER BY item_sales_1w DESC, article_id) AS pop_rank
        FROM item
        QUALIFY pop_rank <= 24;

        -- candidate source 3: bought by the same people in the last 4 weeks
        CREATE OR REPLACE TEMP TABLE baskets AS
        SELECT DISTINCT customer_id, article_id FROM hist WHERE ago <= 28;

        CREATE OR REPLACE TEMP TABLE pairs AS
        SELECT a.article_id AS src, b.article_id AS dst, count(*) AS n
        FROM baskets a JOIN baskets b
          ON a.customer_id = b.customer_id AND a.article_id <> b.article_id
        SEMI JOIN (SELECT DISTINCT article_id FROM rep) r ON a.article_id = r.article_id
        GROUP BY 1, 2
        HAVING count(*) >= 3
        QUALIFY row_number() OVER (PARTITION BY src ORDER BY n DESC, dst) <= 8;

        CREATE OR REPLACE TEMP TABLE co AS
        SELECT customer_id, dst AS article_id, sum(n) AS co_score
        FROM rep JOIN pairs ON rep.article_id = pairs.src
        GROUP BY customer_id, dst
        QUALIFY row_number() OVER (
            PARTITION BY customer_id ORDER BY sum(n) DESC, dst) <= 30;

        CREATE OR REPLACE TEMP TABLE cand AS
        SELECT customer_id, article_id FROM rep
        UNION SELECT customer_id, article_id FROM co
        UNION SELECT customer_id, article_id FROM users CROSS JOIN pop;
    """)
    return con.sql("""
        SELECT c.customer_id, c.article_id,
               (l.article_id IS NOT NULL)::INT AS label,
               rep_rank, pop_rank, co_score,
               item_sales_1w, item_sales_4w, item_price, item_age_days,
               a.product_type_no, a.department_no, a.index_group_no,
               TRY_CAST(a.colour_group_code AS INT) AS colour,
               cu.age, user_purchases, user_days_since, user_price,
               ui_count, ui_days_since,
               item_price - user_price AS price_diff,
               abs(cu.age - buyer_age) AS age_diff
        FROM cand c
        LEFT JOIN labels l USING (customer_id, article_id)
        LEFT JOIN rep USING (customer_id, article_id)
        LEFT JOIN pop USING (article_id)
        LEFT JOIN co USING (customer_id, article_id)
        LEFT JOIN item USING (article_id)
        LEFT JOIN art a USING (article_id)
        LEFT JOIN cust cu USING (customer_id)
        LEFT JOIN user_stats USING (customer_id)
        LEFT JOIN ui USING (customer_id, article_id)
        ORDER BY c.customer_id, c.article_id
    """).df()


def top_k(df, score, k: int = 12) -> dict:
    """{customer_id: [article_id, ...]} ordered by `score`, highest first."""
    ranked = df.assign(score=score).sort_values(
        ["customer_id", "score"], ascending=[True, False], kind="stable"
    )
    best = ranked.groupby("customer_id", sort=False).head(k)
    return best.groupby("customer_id")["article_id"].agg(list).to_dict()


def main():
    con = duckdb.connect()
    con.execute(f"""
        CREATE TEMP TABLE tx AS
        SELECT t_dat, customer_id, article_id, price
        FROM read_parquet('{TRANSACTIONS}');
        CREATE TEMP VIEW art AS SELECT * FROM read_parquet('{ARTICLES}');
        CREATE TEMP VIEW cust AS SELECT * FROM read_parquet('{CUSTOMERS}');
    """)

    val = date.fromisoformat(VAL_START)
    frames = []
    for w in range(TRAIN_WEEKS, 0, -1):
        cutoff = str(val - timedelta(weeks=w))
        df = build_week(con, cutoff)
        # a customer with no hit among the candidates teaches the ranker nothing
        df = df[df.groupby("customer_id")["label"].transform("max") > 0]
        print(f"train week {cutoff}: {len(df):,} rows", flush=True)
        frames.append(df)

    groups = [n for f in frames for n in f.groupby("customer_id", sort=False).size()]
    X = [f[FEATURES].astype("float32") for f in frames]
    y = [f["label"] for f in frames]

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        random_state=42,
        verbose=-1,
    )
    model.fit(pd.concat(X), pd.concat(y), group=groups)

    test = build_week(con, VAL_START)
    truth = load_ground_truth(con)
    pop12 = popularity(con, days=7)

    def pad(preds):
        """Fill short lists with popular items; cold customers get only those."""
        return {
            c: (preds.get(c, []) + [a for a in pop12 if a not in preds.get(c, [])])[:12]
            for c in truth
        }

    total = sum(len(items) for items in truth.values())
    print(f"\nvalidation week {VAL_START}: {len(truth):,} customers")
    print(f"candidates per customer: {len(test) / len(truth):.1f}")
    print(f"candidate recall:        {test['label'].sum() / total:.4f}")

    repurchase = test[test["rep_rank"].notna()]
    scores = model.predict(test[FEATURES].astype("float32"))
    print(f"MAP@12 popularity:       {mapk(truth, pad({})):.5f}")
    print(f"MAP@12 repurchase+pop:   {mapk(truth, pad(top_k(repurchase, -repurchase['rep_rank']))):.5f}")
    print(f"MAP@12 LightGBM ranker:  {mapk(truth, pad(top_k(test, scores))):.5f}")

    print("\ntop features by gain:")
    gains = model.booster_.feature_importance("gain")
    for name, gain in sorted(zip(FEATURES, gains), key=lambda p: -p[1])[:8]:
        print(f"  {name:<18}{gain / gains.sum():.1%}")


if __name__ == "__main__":
    main()
