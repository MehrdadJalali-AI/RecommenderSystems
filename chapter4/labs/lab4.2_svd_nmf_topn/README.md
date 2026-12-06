# Lab 4.2 — Top-N with SVD and NMF

**Tool:** Python (pandas, NumPy, scikit-learn) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter4/labs/lab4.2_svd_nmf_topn/Lab4.2_SVD_NMF_TopN.ipynb) · notebook: [`Lab4.2_SVD_NMF_TopN.ipynb`](Lab4.2_SVD_NMF_TopN.ipynb) · results sheet: [`Lab4.2_Results.pptx`](Lab4.2_Results.pptx)

**Goal:** Factorize the liked matrix with truncated SVD and NMF, recommend top-10 lists and finish the big comparison of Chapters 1–4.

**Scenario:** The start-up wants CF accuracy without comparing every pair of users or movies at request time.

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Liked matrix | rating ≥ 4 → 1; same split as before → row 1 | 5 min |
| 2 | Truncated SVD | k = 20; variance explained → row 2 | 7 min |
| 3 | Recommend + explain | top-10 for user 553; closest liked movie → row 3 | 8 min |
| 4 | How many factors? | k = 10 / 20 / 50 / 100: P@10, coverage → row 4 | 10 min |
| 5 | NMF | k = 20: P@10; name one factor → row 5 | 7 min |
| 6 | Final comparison | all models of Chapters 1–4; which one, why? → row 6 | 8 min |

## Files
- `Lab4.2_SVD_NMF_TopN.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab4.2_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab4.2_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show the k table and explain why more factors give lower precision.

[← Back to Chapter 4](../../README.md)
