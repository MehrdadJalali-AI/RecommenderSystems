# Lab 3.1 — User–User CF: Predicting Ratings

**Tool:** Python (pandas, NumPy) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter3/labs/lab3.1_user_user_cf/Lab3.1_UserUserCF.ipynb) · notebook: [`Lab3.1_UserUserCF.ipynb`](Lab3.1_UserUserCF.ipynb) · results sheet: [`Lab3.1_Results.pptx`](Lab3.1_Results.pptx)

**Goal:** Predict missing ratings from similar users — by hand on a 5 × 5 example, then on MovieLens — and measure the error against simple baselines.

**Scenario:** The start-up wants to show “you'll probably rate this 4.3” next to every movie.

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Pearson by hand | 5 × 5 example: similarity of Anna to 4 users, predict Anna × Toy Story → row 1 | 8 min |
| 2 | Overlap | how many movies do two MovieLens users share? → row 2 | 5 min |
| 3 | Similar users | mean-centred cosine · top-3 neighbours of user 553 → row 3 | 7 min |
| 4 | Predict one rating | user 553 × Reservoir Dogs, k = 20 → row 4 | 8 min |
| 5 | Evaluate | MAE and RMSE: global mean, user mean, k = 5 / 20 / 50 → row 5 | 10 min |
| 6 | Reflect | a neighbour with only 2 shared movies — trust it? → row 6 | 5 min |

## Files
- `Lab3.1_UserUserCF.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab3.1_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab3.1_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Walk me through Anna's prediction of 2.06 — step by step.

[← Back to Chapter 3](../../README.md)
