# Chapter 4 — Model-Based Collaborative Filtering · Lab Exercises

**Recommender Systems** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Two labs on the same MovieLens split as Labs 1.2–3.2: first you build matrix factorization with biases from scratch and train it with stochastic gradient descent, then you factorize the liked matrix with truncated SVD and NMF and finish the big comparison of Chapters 1–4.
The question behind both: *can a compact model of hidden taste factors beat comparing neighbours?*

Interactive study guide: [Chapter 4 page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter4_ModelBasedCF.html)

## The two labs

| Lab | Topic | Tool | Files | Deliverable (ZIP) |
|---|---|---|---|---|
| [4.1](labs/lab4.1_matrix_factorization/) | Matrix Factorization from Scratch | Python (pandas, NumPy) | `Lab4.1_MatrixFactorization.ipynb` · `Lab4.1_Results.pptx` | notebook + results sheet PDF |
| [4.2](labs/lab4.2_svd_nmf_topn/) | Top-N with SVD and NMF | Python (pandas, NumPy, scikit-learn) | `Lab4.2_SVD_NMF_TopN.ipynb` · `Lab4.2_Results.pptx` | notebook + results sheet PDF |

## The dataset — [`../Datasets/ml-latest-small/`](../Datasets/ml-latest-small/)
`ratings.csv` (100,836 ratings by 610 users on 9,724 movies) and `movies.csv` for the titles. As in Chapter 3, no genres or tags are needed.

## How to work
1. Keep the folder structure — the notebooks find `Datasets/` by themselves (on Google Colab they download the files).
2. Lab 4.1 starts with two factors by hand: **do it on paper first**, then check it in code.
3. Fill in every `# TODO`; at the end *Kernel › Restart & Run All* must work (Lab 4.1 trains in plain Python: about 10 s per model).
4. Copy every 👉 number into the results sheet (`.pptx`), add one sentence per row, export as PDF.

## Submission rules
- Groups of **3–5**; start in class, finish before the next session.
- **One representative uploads ONE ZIP per group on Moodle**: `Lab4.1_Group<Nr>.zip`, `Lab4.2_Group<Nr>.zip`.
- A short progress check takes place at the end of each lab.

## Individual home exercise
Train a matrix-factorization recommender (your own SGD, TruncatedSVD or NMF) with k = 10, 20 and 50 and report one metric for each k. Pick two factors, list the five movies at each end, and give each factor a name — or explain why you cannot. Find five neighbours of three movies in factor space.
Submit the notebook as a **GitHub link** and a **300–500-word reflection**: *can you trust a factor you named yourself — and how would you check it?*

## Requirements
Python ≥ 3.10 with pandas, numpy, scikit-learn and jupyter: `pip install -r requirements.txt` (from the repository root).

[← Back to the course](../README.md)
