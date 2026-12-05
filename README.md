# RecommenderSystems

Course materials for **Recommendation Systems and Media Personalization** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg.

## Interactive study guides

Open these in your browser. Each page explains the chapter's concepts with examples, interactive exercises, links to real platforms and a self-check quiz.

| Chapter | Topic | Open |
|---|---|---|
| 1 | Introduction to Recommender Systems | [Open page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter1_Introduction.html) |
| 2 | Content-Based Recommendation | [Open page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter2_ContentBased.html) |
| 3 | Memory-Based Collaborative Filtering | [Open page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter3_MemoryBasedCF.html) |
| 4 | Model-Based Collaborative Filtering | [Open page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter4_ModelBasedCF.html) |
| 5 | Hybrid, Production & Emerging Recommender Systems | [Open page](https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/Chapter5_HybridProduction.html) |

All chapters: <https://mehrdadjalali-ai.github.io/RecommenderSystems/interactive/>

Offline: download the `.html` files from the [`interactive/`](interactive/) folder and open them in any browser.

## Lab exercises

Hands-on labs with notebooks and worksheets.

| Chapter | Topic | Open |
|---|---|---|
| 1 | Introduction — Labs 1.1–1.2 | [chapter1/](chapter1/) |
| 2 | Content-Based Recommendation — Labs 2.1–2.2 | [chapter2/](chapter2/) |
| 3 | Memory-Based Collaborative Filtering — Labs 3.1–3.2 | [chapter3/](chapter3/) |
| 4 | Model-Based Collaborative Filtering — Labs 4.1–4.2 | [chapter4/](chapter4/) |
| 5 | Hybrid, Production & Emerging RS — Labs 5.1–5.2 | [chapter5/](chapter5/) |

## Exam project

Groups of 3–5 build, evaluate and explain a recommender on **their own dataset** — 15-minute presentation (80 %) and report (20 %).
Brief, grading rubric, dataset ideas, templates and a starter notebook: [`project/`](project/) · [PDF brief](project/RS_Exam_Project.pdf)

## Dataset

Most labs use **MovieLens ml-latest-small** (610 users · 9,724 movies · 100,836 ratings) in [`Datasets/ml-latest-small/`](Datasets/ml-latest-small/).
F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM TiiS 5(4): 19. <https://doi.org/10.1145/2827872>

## Requirements

Python ≥ 3.10 with pandas, numpy, scikit-learn and jupyter (optional: sentence-transformers for embeddings):

```bash
pip install -r requirements.txt
```

Every notebook also runs on **Google Colab** (it downloads the data from this repository if it cannot find the `Datasets/` folder).

## Repository layout

```
chapter1/          Chapter 1 labs
chapter2/          Chapter 2 labs
chapter3/          Chapter 3 labs
chapter4/          Chapter 4 labs
chapter5/          Chapter 5 labs
project/           exam project: brief, rubric, templates, starter notebook
interactive/       interactive study guides (GitHub Pages)
Datasets/          MovieLens ml-latest-small
archive/           older notebooks (incl. the previous chapter_02 … chapter_05 folders), kept for reference
```
