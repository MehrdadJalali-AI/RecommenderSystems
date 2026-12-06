# Lab 5.2 — From Notebook to Production Pipeline

**Tool:** Python (pandas, NumPy, scikit-learn) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter5/labs/lab5.2_production_pipeline/Lab5.2_ProductionPipeline.ipynb) · notebook: [`Lab5.2_ProductionPipeline.ipynb`](Lab5.2_ProductionPipeline.ipynb) · results sheet: [`Lab5.2_Results.pptx`](Lab5.2_Results.pptx)

**Goal:** Build a cascade — candidates, ranker, diversity re-ranking, explanations — and check how fast user behaviour drifts.

**Scenario:** The start-up goes live next month: every answer in milliseconds, and the EU Digital Services Act asks platforms to explain the main parameters of their recommender systems.

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Candidate generation | recall of the CF top-N, N = 10 … 500 → row 1 | 8 min |
| 2 | Several sources | CF-200 + 50 popular + 50 CB: recall, size → row 2 | 7 min |
| 3 | Ranking | hybrid ranker on candidates vs. all movies → row 3 | 7 min |
| 4 | Re-ranking (MMR) | λ = 1 / 0.9 / 0.7 / 0.5: P@10, diversity, popular share → row 4 | 10 min |
| 5 | Explain | “because you liked …” for user 553 → row 5 | 6 min |
| 6 | Drift | top-20 liked movies 1996–2000 vs. 2015–2018 → row 6 | 7 min |

## Files
- `Lab5.2_ProductionPipeline.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab5.2_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `ratings.csv`, `movies.csv`, `tags.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab5.2_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Which λ would you ship — and what would you monitor after launch?

[← Back to Chapter 5](../../README.md)
