# Lab 2.1 — Movie Similarity: Genres vs. TF-IDF

**Tool:** Python (pandas, scikit-learn) · groups of 3–5 · start in class, finish before the next session

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter2/labs/lab2.1_movie_similarity/Lab2.1_MovieSimilarity.ipynb) · notebook: [`Lab2.1_MovieSimilarity.ipynb`](Lab2.1_MovieSimilarity.ipynb) · results sheet: [`Lab2.1_Results.pptx`](Lab2.1_Results.pptx)

**Goal:** Represent every MovieLens movie as a vector and find the movies most similar to *Toy Story* — first with genres only, then with genres + user tags.

**Scenario:** A user just finished *Toy Story*. What should the “More like this” row show?

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Build one text per movie | genres + tags · how many movies have tags? → row 1 | 5 min |
| 2 | Jaccard on genres | `str.get_dummies("|")` · top-5 for Toy Story · count the ties → row 2 | 7 min |
| 3 | TF-IDF vectors | `TfidfVectorizer(stop_words="english", min_df=2)` · top-6 terms of Toy Story → row 3 | 8 min |
| 4 | Cosine top-5 | `cosine_similarity` · Toy Story and The Matrix → row 4 | 8 min |
| 5 | Compare | which list would you show, and why? → row 5 | 6 min |
| 6 | Reflect | what happens to a movie without tags? → row 6 | 6 min |

## Files
- `Lab2.1_MovieSimilarity.ipynb` — notebook template (fill in the `# TODO` cells)
- `Lab2.1_Results.pptx` — editable results sheet
- `../../../Datasets/ml-latest-small/` · `movies.csv`, `tags.csv`

## What to submit (Moodle)
- ZIP: your notebook (.ipynb) + results sheet as PDF → `Lab2.1_Group<Nr>.zip`
- One representative uploads **one file per group** · deadline: before the next session

**Progress check (end of session):** Show your two Toy Story lists and explain which one you would ship.

[← Back to Chapter 2](../../README.md)
