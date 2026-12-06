# Chapter 1 — Introduction to Recommender Systems · Lab Exercises

**Recommender Systems** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Two labs: first you take a real recommender apart without code, then you build your first one in Python.
The question behind both: *what does a platform know about you — and how good is the list it shows you?*

Interactive study guide: [Chapter 1 page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter1_Introduction.html)

## The two labs

| Lab | Topic | Tool | Files | Deliverable |
|---|---|---|---|---|
| [1.1](labs/lab1.1_recommender_detective/) | Recommender Detective | your phone or laptop | `Lab1.1_Worksheet.pptx` | worksheet PDF incl. 1 cold-start screenshot |
| [1.2](labs/lab1.2_first_recommender/) | Your First Recommender in Python | Python (pandas) | `Lab1.2_FirstRecommender.ipynb` · `Lab1.2_Results.pptx` | ZIP: notebook + results sheet PDF |

## Open the notebooks

| Lab | Who | Notebook | Colab | Results sheet |
|---|---|---|---|---|
| [Lab 1.1 · Recommender Detective (no code)](labs/lab1.1_recommender_detective/) | group 3–5 | — (worksheet only) | — | [`Lab1.1_Worksheet.pptx`](labs/lab1.1_recommender_detective/Lab1.1_Worksheet.pptx) |
| [Lab 1.2 · Your First Recommender in Python](labs/lab1.2_first_recommender/) | group 3–5 | [`Lab1.2_FirstRecommender.ipynb`](labs/lab1.2_first_recommender/Lab1.2_FirstRecommender.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter1/labs/lab1.2_first_recommender/Lab1.2_FirstRecommender.ipynb) | [`Lab1.2_Results.pptx`](labs/lab1.2_first_recommender/Lab1.2_Results.pptx) |

In Colab: **File › Save a copy in Drive** first, otherwise your changes are lost.

## The dataset — [`../Datasets/ml-latest-small/`](../Datasets/ml-latest-small/)

| File | Rows · columns | Contents |
|---|---|---|
| `ratings.csv` | 100,836 · 4 | userId, movieId, rating (0.5–5 stars), timestamp |
| `movies.csv` | 9,742 · 3 | movieId, title (with year), genres separated by `\|` |

## How to work
1. Download or clone the repository and **keep the folder structure** — the notebook finds `Datasets/` by itself.
2. Open the notebook of the lab in **Jupyter**, **VS Code** or **Google Colab**.
3. Fill in every cell marked `# TODO`; at the end *Kernel › Restart & Run All* must work.
4. Write your numbers and answers into the lab's worksheet (`.pptx`) and export it as PDF.

## Submission rules
- Work in **groups of 3–5**; start in class, finish before the next session.
- **One representative uploads ONE file per group on Moodle.**
- File names: `Lab1.1_Group<Nr>.pdf` and `Lab1.2_Group<Nr>.zip`.
- Deadline: **before the next session**.
- A short progress check takes place at the end of each lab.

## Requirements
- Lab 1.1: a phone or laptop with one of Netflix, Spotify, YouTube, Amazon or TikTok
- Lab 1.2: Python ≥ 3.10 with pandas, numpy and jupyter: `pip install -r requirements.txt` (from the repository root) — or Google Colab

[← Back to the course](../README.md)
