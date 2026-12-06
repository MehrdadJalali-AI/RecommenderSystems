# Lab 3.2 — Item–Item CF and the Big Comparison

**Tool:** Python (pandas, NumPy) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter3/labs/lab3.2_item_item_cf/Lab3.2_ItemItemCF.ipynb) · notebook: [`Lab3.2_ItemItemCF.ipynb`](Lab3.2_ItemItemCF.ipynb) · results sheet: [`Lab3.2_Results.pptx`](Lab3.2_Results.pptx)

**Goal:** Build item–item and user–user top-10 recommenders and compare them with random, popularity (Lab 1.2) and content-based (Lab 2.2).

**Scenario:** The start-up must choose ONE recommender for its home page. Which one — and why?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Liked matrix | rating ≥ 4 in training → 1 · same split as Labs 1.2 and 2.2 → row 1 | 5 min |
| 2 | Item–item similarity | cosine between item columns · neighbours of Toy Story, compare with Lab 2.1 → row 2 | 8 min |
| 3 | Recommend + explain | top-10 for user 553 + “because you liked …” → row 3 | 8 min |
| 4 | User–user top-N | 20 most similar users, add up their likes → row 4 | 7 min |
| 5 | Evaluate | P@10, R@10, coverage for all models → row 5 | 10 min |
| 6 | Reflect | which model would you ship, and why? → row 6 | 7 min |

## Files
- `Lab3.2_ItemItemCF.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab3.2_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab3.2_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show your comparison table and defend the model you would ship.

[← Back to Chapter 3](../../README.md)
