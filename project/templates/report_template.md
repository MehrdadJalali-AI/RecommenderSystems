# <Project title> — Project Report

**Recommender Systems** · Group <Nr> · <names> · GitHub: <link>

*About 8 pages, following the structure of the presentation. Every number must come from the submitted notebook.*

## 1 · Problem statement and dataset (≈ 1 page)
- Problem and target users
- Source, licence, size, sparsity, long tail, time span (table)
- Cleaning and subset decisions — and why

## 2 · Evaluation setup (≈ 0.5 page)
- Time-based split, what counts as relevant, K, metrics (at least two top-N metrics + coverage)

## 3 · Baselines (≈ 0.5 page)
- Random and popularity: results and what they tell you about the data

## 4 · Content-based recommender (≈ 1 page)
- Item features, representation (TF-IDF, embeddings …), user profile, results, one example list

## 5 · Collaborative filtering (≈ 1.5 pages)
- Method(s), parameter choice with a table, results, comparison

## 6 · Hybrid recommender (≈ 1 page)
- The blind spot, the strategy, the number that proves the improvement

## 7 · Results and explanations (≈ 1 page)
- One table with all methods; results by user group; three explained recommendations — are they convincing?

## 8 · Production and responsible use (≈ 0.5 page)
- Pipeline sketch, cold start, monitoring, one risk with the relevant rule (DSA, AI Act or GDPR) and a mitigation

## 9 · Conclusion and reflection (≈ 1 page)
- The answer to the problem statement
- What did not work, what you would do with more time
- **Who did what**

## Appendix
### A · Dataset card
| Field | Value |
|---|---|
| Name, source, licence | |
| Collected by, time span | |
| Users / items / interactions (after cleaning) | |
| Interaction type and relevance threshold | |
| Item information used | |
| Known biases and limitations | |

### B · Parameter table
| Method | Parameter | Values tried | Chosen | Why |
|---|---|---|---|---|

### C · Full results table
*(paste `results.csv`)*

### D · How to reproduce
*(data download, `pip install -r requirements.txt`, notebook name, run time)*
