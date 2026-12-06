# Lab 1.2 — Your First Recommender in Python

**Tool:** Python (pandas) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter1/labs/lab1.2_first_recommender/Lab1.2_FirstRecommender.ipynb) · notebook: [`Lab1.2_FirstRecommender.ipynb`](Lab1.2_FirstRecommender.ipynb) · results sheet: [`Lab1.2_Results.pptx`](Lab1.2_Results.pptx)

**Goal:** Build a popularity recommender on MovieLens and measure whether it beats random guessing.

**Scenario:** A streaming start-up has 610 users and 9,724 movies — and no recommender yet. What should the home page show?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Load and look | `nunique()` · `len()` → users, movies, ratings → row 1 | 5 min |
| 2 | Measure sparsity | density = ratings ÷ (users × movies) → row 2 | 5 min |
| 3 | Explicit → implicit | `rating >= 4` counts as *liked*: what share is liked? → row 3 | 5 min |
| 4 | Build the top-10 | `groupby` + `sort_values`: by number of likes vs. by mean rating (≥ 50 ratings) → row 4 | 8 min |
| 5 | Evaluate | hide each user's last 20 % · Precision@10 and Recall@10 for popularity vs. random → row 5 | 12 min |
| 6 | Reflect | which users does popularity serve badly — and why? → row 6 | 5 min |

## Files
- `Lab1.2_FirstRecommender.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab1.2_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`

## How to work
Open the notebook in Jupyter or VS Code from inside the repository — it finds the `Datasets/` folder by itself.
On Google Colab, upload only the notebook: it downloads the two CSV files from this repository.

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF
- One representative uploads **one file per group**: `Lab1.2_Group<Nr>.zip`
- Deadline: before the next session

**Progress check (end of session):** Show your Precision@10 for popularity vs. random — and explain the gap.

[← Back to Chapter 1](../../README.md)
