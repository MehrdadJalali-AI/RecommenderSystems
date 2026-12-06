# Lab 4.1 — Matrix Factorization from Scratch

**Tool:** Python (pandas, NumPy) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter4/labs/lab4.1_matrix_factorization/Lab4.1_MatrixFactorization.ipynb) · notebook: [`Lab4.1_MatrixFactorization.ipynb`](Lab4.1_MatrixFactorization.ipynb) · results sheet: [`Lab4.1_Results.pptx`](Lab4.1_Results.pptx)

**Goal:** Learn hidden taste factors with stochastic gradient descent, predict missing ratings and beat user–user CF from Lab 3.1.

**Scenario:** The predicted-stars feature from Lab 3.1 is too slow at scale. Can a compact model do it better?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Two factors by hand | Anna · Action Hero and Anna · Love Story → row 1 | 5 min |
| 2 | Biases only | μ + b_u + b_i (k = 0): MAE, RMSE → row 2 | 8 min |
| 3 | Train MF (k = 20) | fill in the SGD update; train and test RMSE per epoch → row 3 | 10 min |
| 4 | Compare with Lab 3.1 | MAE / RMSE vs. user–user CF → row 4 | 5 min |
| 5 | Regularisation and k | k = 2 / 50, λ = 0 vs. 0.05 → row 5 | 10 min |
| 6 | Look inside | item biases; Toy Story neighbours in factor space → row 6 | 7 min |

## Files
- `Lab4.1_MatrixFactorization.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab4.1_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab4.1_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show your learning curve and explain the gap between training and test RMSE.

[← Back to Chapter 4](../../README.md)
