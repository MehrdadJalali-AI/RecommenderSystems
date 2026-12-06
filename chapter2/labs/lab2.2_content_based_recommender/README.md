# Lab 2.2 — Build and Evaluate a Content-Based Recommender

**Tool:** Python (pandas, scikit-learn) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter2/labs/lab2.2_content_based_recommender/Lab2.2_ContentBasedRecommender.ipynb) · notebook: [`Lab2.2_ContentBasedRecommender.ipynb`](Lab2.2_ContentBasedRecommender.ipynb) · results sheet: [`Lab2.2_Results.pptx`](Lab2.2_Results.pptx)

**Goal:** Give every MovieLens user a personal top-10 from TF-IDF vectors and test it against the popularity baseline of Lab 1.2.

**Scenario:** The start-up from Lab 1.2 wants a personal home page. Is content-based better than “most popular”?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Vectors + split | TF-IDF from Lab 2.1 · last 20 % of each user hidden (Lab 1.2) → row 1 | 5 min |
| 2 | User profile | mean of the liked movies' vectors · top terms of user 553 → row 2 | 8 min |
| 3 | Recommend + explain | `X @ profile` · top-10 unseen · “because you liked …” → row 3 | 8 min |
| 4 | Evaluate | Precision@10, Recall@10, coverage vs. popularity → row 4 | 10 min |
| 5 | Improve | only movies with ≥ 20 ratings · hybrid content × log(1 + likes) → row 5 | 8 min |
| 6 | Reflect | why does popularity win offline? why use content-based anyway? → row 6 | 6 min |

## Files
- `Lab2.2_ContentBasedRecommender.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab2.2_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`, `tags.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab2.2_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show your results table and defend one model for a real product.

[← Back to Chapter 2](../../README.md)
