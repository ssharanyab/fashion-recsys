# fashion-recsys

Recommends 12 articles per customer for the next week, using the
[H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
data (31.8M transactions, 1.36M customers, 104.5k articles).

## Approach
1. **Candidates** (about 59 per customer): recent repurchases, items co-bought with them, last week's best sellers.
2. **Ranker**: LightGBM LambdaRank on item, customer and customer-item features.
3. **Evaluation**: time-based split. Trained on the weeks starting 2020-08-26, 09-02 and 09-09;
   scored on 2020-09-16 to 09-22. Features only use data from before each week.

## Results
MAP@12 over the 68,984 customers who bought in the validation week (local split, not a Kaggle submission):

| Model | MAP@12 |
|---|---|
| Popularity (last 7 days) | 0.00875 |
| Repurchase + popularity | 0.02465 |
| **LightGBM ranker** | **0.03422** |

Candidate recall is 0.1035: only about 10% of real purchases are among the candidates,
so better candidate generation is the main thing to improve.

## Run it
Put the Kaggle CSVs in `data/raw/`, then:

```
uv sync
uv run python src/data.py
uv run python -m src.ranker
uv run pytest
```

## Planned work

```
Still to build
WP	What	Priority	Planned day
WP3	Repurchase baseline	Must have	Tue Dec 22
WP4	Co-purchase candidates	Should have	Tue Dec 22
WP5	Candidate set builder, with candidate recall	Must have	Wed Dec 23
WP6	Ranker training data and features, the hardest step	Must have	Wed and Thu
WP7	LightGBM ranker, the first big result	Must have	Thu Dec 24
WP8	Embeddings and FAISS	Should have	Fri Dec 25
WP9	FastAPI service with tests	Must have	Fri Dec 25
WP10	MLflow tracking	Must have	Sat Dec 26
WP11	Docker, CI and deploy	Must have	Sat Dec 26
WP12	Latency benchmark	Must have	Sat or Sun
WP13	README, demo video, mock interview	Must have	Sun Dec 27
```
