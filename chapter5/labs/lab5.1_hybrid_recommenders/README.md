# Lab 5.1 — Hybrid Recommenders

**Tool:** Python (pandas, NumPy, scikit-learn) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter5/labs/lab5.1_hybrid_recommenders/Lab5.1_HybridRecommenders.ipynb) · notebook: [`Lab5.1_HybridRecommenders.ipynb`](Lab5.1_HybridRecommenders.ipynb) · results sheet: [`Lab5.1_Results.pptx`](Lab5.1_Results.pptx)

**Goal:** Combine popularity, content-based and collaborative filtering — weighted, switching and mixed — and test when each hybrid helps.

**Scenario:** The start-up has three recommenders from Chapters 1–4. Which one should it use — or how should it combine them?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Weighted score by hand | 0.6 · CF + 0.4 · CB for one movie → row 1 | 5 min |
| 2 | Three models, one scale | min–max per user; P@10 of each model → row 2 | 7 min |
| 3 | Weighted hybrid | α = 0 … 1: P@10 and coverage → row 3 | 8 min |
| 4 | New users: switching | only 3 / 5 / 10 / 20 known ratings → row 4 | 10 min |
| 5 | New movies: mixed | 8 CF + 2 content-based slots for new movies → row 5 | 8 min |
| 6 | Your design | which hybrid for the start-up, and its price → row 6 | 7 min |

## Files
- `Lab5.1_HybridRecommenders.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab5.1_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`, `tags.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab5.1_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show your switching rule and the number that supports it.

[← Back to Chapter 5](../../README.md)
