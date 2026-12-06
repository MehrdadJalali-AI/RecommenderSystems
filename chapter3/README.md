# Chapter 3 — Memory-Based Collaborative Filtering · Lab Exercises

**Recommender Systems** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Two labs on the same MovieLens split as Labs 1.2 and 2.2: first you predict missing ratings from similar users (by hand, then in code), then you build item–item and user–user top-10 recommenders and compare every model of the course so far.
The question behind both: *can the behaviour of other users beat popularity and content?*

Interactive study guide: [Chapter 3 page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter3_MemoryBasedCF.html)

## The two labs

| Lab | Topic | Tool | Files | Deliverable (ZIP) |
|---|---|---|---|---|
| [3.1](labs/lab3.1_user_user_cf/) | User–User CF — Predicting Ratings | Python (pandas, NumPy) | `Lab3.1_UserUserCF.ipynb` · `Lab3.1_Results.pptx` | notebook + results sheet PDF |
| [3.2](labs/lab3.2_item_item_cf/) | Item–Item CF and the Big Comparison | Python (pandas, NumPy) | `Lab3.2_ItemItemCF.ipynb` · `Lab3.2_Results.pptx` | notebook + results sheet PDF |

## Open the notebooks

| Lab | Who | Notebook | Colab | Results sheet |
|---|---|---|---|---|
| [Lab 3.1 · User–User CF: Predicting Ratings](labs/lab3.1_user_user_cf/) | group 3–5 | [`Lab3.1_UserUserCF.ipynb`](labs/lab3.1_user_user_cf/Lab3.1_UserUserCF.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter3/labs/lab3.1_user_user_cf/Lab3.1_UserUserCF.ipynb) | [`Lab3.1_Results.pptx`](labs/lab3.1_user_user_cf/Lab3.1_Results.pptx) |
| [Lab 3.2 · Item–Item CF and the Big Comparison](labs/lab3.2_item_item_cf/) | group 3–5 | [`Lab3.2_ItemItemCF.ipynb`](labs/lab3.2_item_item_cf/Lab3.2_ItemItemCF.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter3/labs/lab3.2_item_item_cf/Lab3.2_ItemItemCF.ipynb) | [`Lab3.2_Results.pptx`](labs/lab3.2_item_item_cf/Lab3.2_Results.pptx) |

In Colab: **File › Save a copy in Drive** first, otherwise your changes are lost.

## The dataset — [`../Datasets/ml-latest-small/`](../Datasets/ml-latest-small/)
`ratings.csv` (100,836 ratings by 610 users on 9,724 movies) and `movies.csv` for the titles. No genres or tags are needed — that is the point of collaborative filtering.

## How to work
1. Keep the folder structure — the notebooks find `Datasets/` by themselves (on Google Colab they download the files).
2. Lab 3.1 starts with a 5 × 5 example: **do it on paper first**, then check it in code.
3. Fill in every `# TODO`; at the end *Kernel › Restart & Run All* must work.
4. Copy every 👉 number into the results sheet (`.pptx`), add one sentence per row, export as PDF.

## Submission rules
- Groups of **3–5**; start in class, finish before the next session.
- **One representative uploads ONE ZIP per group on Moodle**: `Lab3.1_Group<Nr>.zip`, `Lab3.2_Group<Nr>.zip`.
- A short progress check takes place at the end of each lab.

## Individual home exercise
Build an **item–item** collaborative filter for the same 3 movies you used in the Chapter 2 home exercise, put the CF and content-based top-5 lists side by side and explain two surprising differences.
Submit the notebook as a **GitHub link** and a **300–500-word reflection**: *when are “same fans” a better reason to recommend a movie than “same features” — and when worse?*

## Requirements
Python ≥ 3.10 with pandas, numpy and jupyter: `pip install -r requirements.txt` (from the repository root). Memory: about 0.5 GB for the 610 × 9,724 matrices.

[← Back to the course](../README.md)
