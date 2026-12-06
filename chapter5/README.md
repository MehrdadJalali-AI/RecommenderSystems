# Chapter 5 — Hybrid, Production & Emerging Recommender Systems · Lab Exercises

**Recommender Systems** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Two labs on the same MovieLens split as all labs since Lab 1.2: first you combine popularity, content-based and collaborative filtering into weighted, switching and mixed hybrids, then you turn them into a production-style pipeline — candidate generation, ranking, diversity re-ranking, explanations — and check how fast user behaviour drifts.
The question behind both: *how do the models of Chapters 1–4 become a recommender a real platform can run?*

Interactive study guide: [Chapter 5 page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter5_HybridProduction.html)

## The two labs

| Lab | Topic | Tool | Files | Deliverable (ZIP) |
|---|---|---|---|---|
| [5.1](labs/lab5.1_hybrid_recommenders/) | Hybrid Recommenders | Python (pandas, NumPy, scikit-learn) | `Lab5.1_HybridRecommenders.ipynb` · `Lab5.1_Results.pptx` | notebook + results sheet PDF |
| [5.2](labs/lab5.2_production_pipeline/) | From Notebook to Production Pipeline | Python (pandas, NumPy, scikit-learn) | `Lab5.2_ProductionPipeline.ipynb` · `Lab5.2_Results.pptx` | notebook + results sheet PDF |

## Open the notebooks

| Lab | Who | Notebook | Colab | Results sheet |
|---|---|---|---|---|
| [Lab 5.1 · Hybrid Recommenders](labs/lab5.1_hybrid_recommenders/) | group 3–5 | [`Lab5.1_HybridRecommenders.ipynb`](labs/lab5.1_hybrid_recommenders/Lab5.1_HybridRecommenders.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter5/labs/lab5.1_hybrid_recommenders/Lab5.1_HybridRecommenders.ipynb) | [`Lab5.1_Results.pptx`](labs/lab5.1_hybrid_recommenders/Lab5.1_Results.pptx) |
| [Lab 5.2 · From Notebook to Production Pipeline](labs/lab5.2_production_pipeline/) | group 3–5 | [`Lab5.2_ProductionPipeline.ipynb`](labs/lab5.2_production_pipeline/Lab5.2_ProductionPipeline.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MehrdadJalali-AI/RecommenderSystems/blob/main/chapter5/labs/lab5.2_production_pipeline/Lab5.2_ProductionPipeline.ipynb) | [`Lab5.2_Results.pptx`](labs/lab5.2_production_pipeline/Lab5.2_Results.pptx) |

In Colab: **File › Save a copy in Drive** first, otherwise your changes are lost.

## The dataset — [`../Datasets/ml-latest-small/`](../Datasets/ml-latest-small/)
`ratings.csv`, `movies.csv` and `tags.csv` (content-based scores use genres and tags as in Chapter 2).

## How to work
1. Keep the folder structure — the notebooks find `Datasets/` by themselves (on Google Colab they download the files).
2. Both notebooks rebuild the three recommenders of the course in one setup cell (about 20 seconds).
3. Fill in every `# TODO`; at the end *Kernel › Restart & Run All* must work (Lab 5.2: about 2 minutes).
4. Copy every 👉 number into the results sheet (`.pptx`), add one sentence per row, export as PDF.

## Submission rules
- Groups of **3–5**; start in class, finish before the next session.
- **One representative uploads ONE ZIP per group on Moodle**: `Lab5.1_Group<Nr>.zip`, `Lab5.2_Group<Nr>.zip`.
- A short progress check takes place at the end of each lab.

## Individual home exercise
Design a **hybrid recommender for a real platform** of your choice (music, news, e-commerce, jobs, POI …) as a production pipeline: data, hybrid strategy, candidates → ranking → re-ranking, cold start, monitoring and one responsible-AI risk. Include one pipeline diagram and one prototype step (e.g. Lab 5.1/5.2 adapted).
Submit as a **GitHub link** and a **300–500-word reflection**: *which DSA obligation would apply to your platform — and how would your design meet it?*

## Next: the exam project
Design, build and evaluate your own recommender on your own dataset: [`../project/`](../project/).

## Requirements
Python ≥ 3.10 with pandas, numpy, scikit-learn and jupyter: `pip install -r requirements.txt` (from the repository root).

[← Back to the course](../README.md)
