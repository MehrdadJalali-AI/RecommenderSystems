# Recommender Systems — Group Exam Project

**Prof. Dr. Mehrdad Jalali** · SRH University of Applied Sciences Heidelberg

## Overview

Each group (3–5 students) builds, evaluates and explains a **personalized recommender system on its own dataset**, using the methods of Chapters 1–5.

**Grade:** 80 % presentation (15 minutes) and 20 % report.

> The question every group answers: **“Does our recommender help these users find what they want — better than a simple baseline — and how do we prove it?”**

## Dataset

Each group chooses **its own** dataset. **MovieLens is not accepted** (it is the course's lab dataset). The dataset must have:

- user–item **interactions**: ratings, clicks, plays, purchases, likes …
- at least **500 users**, **500 items** and **10,000 interactions** (after cleaning)
- a **timestamp** or order for every interaction (for the time-based split)
- **item information** for content-based recommendation: categories, tags, descriptions, text …
- an **open licence** or terms that allow educational use

Ideas and sources: [`datasets.md`](datasets.md). Real data only — no synthetic or toy data.

Each group also writes a short **problem statement**: which recommendation problem this dataset should help to solve, and for whom (e.g. *“help new readers of a book platform find a first book they finish”*).

## Required components

| Chapter | Component | Minimum |
|---|---|---|
| 1 | **Baselines** | random and popularity |
| 2 | **Content-based** | one method on item information (TF-IDF, embeddings …) |
| 3–4 | **Collaborative filtering** | at least one memory-based (user–user / item–item) or model-based (SVD, MF, NMF, ALS) method, with a justified parameter choice |
| 5 | **Hybrid** | one strategy (weighted, switching, mixed, cascade …) that fixes a **named blind spot** of your data |
| all | **Evaluation** | the same **time-based split** for all methods; at least **two top-N metrics** (P@K, R@K, NDCG@K, HitRate@K) plus **coverage** |
| all | **Explanations** | three recommendations explained (“because you liked …”, shared features …) |
| 5 | **Production & responsibility** | a pipeline sketch, a cold-start and monitoring plan, one responsible-AI risk with the relevant rule (DSA, AI Act or GDPR) |

Start from the [**starter notebook**](starter/Project_Starter.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/project/starter/Project_Starter.ipynb) — it runs all of these steps on any interaction file once you fill in your column names.

## Part A — Presentation (80 %)

**15 minutes** per group, plus questions. **Every member presents a part.** Slides must use the **SRH slide template**.

Suggested slides:

| # | Slides | What to show |
|---|---|---|
| 1 | Problem & dataset (1–2) | Problem statement and users; source, licence, size, sparsity, long tail, time span |
| 2 | Evaluation setup (1) | Time-based split, what counts as relevant, metrics, K |
| 3 | Baselines (1) | Random and popularity — the bar every method must beat |
| 4 | Content-based (1–2) | Item features, user profile, results, one example list |
| 5 | Collaborative filtering (2) | Method(s), parameter choice (neighbours / factors) with a small table, results |
| 6 | Hybrid (1–2) | The blind spot it fixes, the strategy, the number that proves it |
| 7 | Results & explanations (2) | One table with all methods; results by user group (light vs. heavy users); three explained recommendations |
| 8 | Production & responsibility (1) | Pipeline sketch (candidates → ranking → re-ranking), cold start, monitoring, one risk + rule |
| 9 | Conclusion (1) | The answer to the problem statement and lessons learned |

## Part B — Report (20 %)

About **8 pages**, following the same structure as the presentation, plus a short **reflection**: what did not work, what you would do with more time, and **who did what**.

**Appendix:** dataset card, parameter table, full results table (`results.csv`), link to the GitHub repository.
Template: [`templates/report_template.md`](templates/report_template.md).

The GitHub repository must contain the notebook(s), a README that explains how to get the data and run the code, and `requirements.txt`. *Restart & Run All* must reproduce every number in the slides and the report.

## Grading

| Part | Criterion | Points |
|---|---|---|
| Presentation | Problem statement & dataset | 10 |
| Presentation | Evaluation setup & baselines | 10 |
| Presentation | Content-based recommender | 10 |
| Presentation | Collaborative filtering | 15 |
| Presentation | Hybrid recommender | 10 |
| Presentation | Results, interpretation & explanations | 10 |
| Presentation | Production & responsible use | 5 |
| Presentation | Clarity, time, answers to questions | 10 |
| Report | Documentation, reproducibility, reflection | 20 |
| | **Total** | **100** |

Detailed levels for every criterion: [`RUBRIC.md`](RUBRIC.md).

## Milestones

| When | What |
|---|---|
| After Chapter 2 | **Project proposal** (1 page): group, dataset, licence, problem statement — approved by the lecturer. Template: [`templates/proposal_template.md`](templates/proposal_template.md) |
| After Chapter 4 | **Check-in** (5 min in class): data loaded, split done, baselines and first CF results |
| Exam day | **Presentation** (15 min + questions) |
| One week after the presentation | **Report** and final GitHub repository |

## Submission

The group lead uploads **one ZIP** on Moodle (`RS_Project_Group<Nr>.zip`): slides, report (PDF), notebook/code and the GitHub link.

> The report is due **one week after the presentation**.

## Files in this folder

| File | Purpose |
|---|---|
| [`starter/Project_Starter.ipynb`](starter/Project_Starter.ipynb) | Working skeleton: load → split → baselines → content-based → CF → hybrid → evaluation → explanations |
| [`RUBRIC.md`](RUBRIC.md) | What earns full, good, sufficient or few points per criterion |
| [`datasets.md`](datasets.md) | Dataset ideas and the checklist your dataset must pass |
| [`templates/proposal_template.md`](templates/proposal_template.md) | One-page project proposal |
| [`templates/report_template.md`](templates/report_template.md) | Report structure with the dataset card |

[← Back to the course](../README.md)
