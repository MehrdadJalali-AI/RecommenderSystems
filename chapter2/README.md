# Chapter 2 — Content-Based Recommendation · Lab Exercises

**Recommender Systems** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Two labs on the same MovieLens data: first you turn movies into vectors and compare similarity measures, then you build a full content-based recommender and test it against the popularity baseline from Lab 1.2.
The question behind both: *can we recommend “more of what you love” — and is it better than “most popular”?*

Interactive study guide: [Chapter 2 page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter2_ContentBased.html)

## The two labs

| Lab | Topic | Tool | Files | Deliverable (ZIP) |
|---|---|---|---|---|
| [2.1](labs/lab2.1_movie_similarity/) | Movie Similarity — Genres vs. TF-IDF | Python (pandas, scikit-learn) | `Lab2.1_MovieSimilarity.ipynb` · `Lab2.1_Results.pptx` | notebook + results sheet PDF |
| [2.2](labs/lab2.2_content_based_recommender/) | Build and Evaluate a Content-Based Recommender | Python (pandas, scikit-learn) | `Lab2.2_ContentBasedRecommender.ipynb` · `Lab2.2_Results.pptx` | notebook + results sheet PDF |

Lab 2.2 reuses the TF-IDF vectors of Lab 2.1 and the time split of Lab 1.2, so the numbers can be compared directly.

## Open the notebooks

| Lab | Who | Notebook | Colab | Results sheet |
|---|---|---|---|---|
| [Lab 2.1 · Movie Similarity — Genres vs. TF-IDF](labs/lab2.1_movie_similarity/) | group 3–5 | [`Lab2.1_MovieSimilarity.ipynb`](labs/lab2.1_movie_similarity/Lab2.1_MovieSimilarity.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter2/labs/lab2.1_movie_similarity/Lab2.1_MovieSimilarity.ipynb) | [`Lab2.1_Results.pptx`](labs/lab2.1_movie_similarity/Lab2.1_Results.pptx) |
| [Lab 2.2 · Build and Evaluate a Content-Based Recommender](labs/lab2.2_content_based_recommender/) | group 3–5 | [`Lab2.2_ContentBasedRecommender.ipynb`](labs/lab2.2_content_based_recommender/Lab2.2_ContentBasedRecommender.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter2/labs/lab2.2_content_based_recommender/Lab2.2_ContentBasedRecommender.ipynb) | [`Lab2.2_Results.pptx`](labs/lab2.2_content_based_recommender/Lab2.2_Results.pptx) |

In Colab: **File › Save a copy in Drive** first, otherwise your changes are lost.

## The dataset — [`../Datasets/ml-latest-small/`](../Datasets/ml-latest-small/)

| File | Rows · columns | Contents |
|---|---|---|
| `movies.csv` | 9,742 · 3 | movieId, title, genres separated by `\|` |
| `tags.csv` | 3,683 · 4 | userId, movieId, tag, timestamp — free-text tags written by users |
| `ratings.csv` | 100,836 · 4 | userId, movieId, rating, timestamp (Lab 2.2) |

Only 16 % of the movies have at least one tag — you will see why that matters.

## How to work
1. Download or clone the repository and **keep the folder structure** — the notebooks find `Datasets/` by themselves (on Google Colab they download the files).
2. Fill in every cell marked `# TODO`; at the end *Kernel › Restart & Run All* must work.
3. Copy every 👉 number into the lab's results sheet (`.pptx`), add one sentence per row, export as PDF.

## Submission rules
- Groups of **3–5**; start in class, finish before the next session.
- **One representative uploads ONE ZIP per group on Moodle**: `Lab2.1_Group<Nr>.zip`, `Lab2.2_Group<Nr>.zip`.
- A short progress check takes place at the end of each lab.

## Individual home exercise
Build your own content-based recommender on MovieLens: features from genres and/or tags, one-hot or TF-IDF, cosine similarity, top-5 for three movies of your choice, with explanations.
Submit the notebook as a **GitHub link** and a **300–500-word reflection**: *does your system recommend movies because of real similarity, or mainly because they share the same genre?*

## Requirements
Python ≥ 3.10 with pandas, numpy, scikit-learn and jupyter: `pip install -r requirements.txt` (from the repository root).
Optional for the embeddings part of the lecture: `pip install sentence-transformers`.

[← Back to the course](../README.md)
