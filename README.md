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

## Status
- **Done:** data conversion, time-based evaluation, popularity and repurchase baselines, candidate generation, LightGBM ranker.
- **In progress:** serving (FastAPI).
- **Next:** better candidate recall (embeddings and FAISS), experiment tracking, Docker, CI and deploy, latency benchmark.

## Limitations
- Training uses only customers with at least one purchase among their candidates. This is standard for ranking, since a group with no hit teaches the ranker nothing.
- Evaluation covers only customers who bought in the validation week, so it says nothing about who will buy at all.
- The training window is short: three weeks.
