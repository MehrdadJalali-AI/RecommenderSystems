# Exam Project — Grading Rubric

**Recommender Systems** · Prof. Dr. Mehrdad Jalali · SRH University of Applied Sciences Heidelberg

Presentation 80 points · Report 20 points · Total 100 points.
Each criterion has four levels. The points in brackets are guide values; points in between are possible.

## Presentation (80)

### 1 · Problem statement & dataset — 10
| Level | Description |
|---|---|
| Excellent (9–10) | Clear problem and target users; dataset source, licence, size, sparsity, long tail and time span shown; data cleaning decisions explained |
| Good (7–8) | Problem and dataset clear; one of the statistics or the licence missing |
| Sufficient (5–6) | Dataset described, but the problem statement is vague or the dataset barely meets the requirements |
| Insufficient (0–4) | No problem statement, MovieLens or synthetic data, or requirements not met |

### 2 · Evaluation setup & baselines — 10
| Level | Description |
|---|---|
| Excellent (9–10) | Time-based split, relevance definition and K justified for this domain; random and popularity baselines on the same split; ≥ 2 top-N metrics + coverage |
| Good (7–8) | Correct setup and both baselines; justification thin |
| Sufficient (5–6) | Random split, or only one baseline, or only one metric |
| Insufficient (0–4) | No baselines, or methods evaluated on different splits |

### 3 · Content-based recommender — 10
| Level | Description |
|---|---|
| Excellent (9–10) | Item features chosen for the domain and compared (e.g. TF-IDF vs. embeddings or two feature sets); user profile explained; result interpreted |
| Good (7–8) | Working content-based recommender with sensible features and results |
| Sufficient (5–6) | Works, but features or results not explained |
| Insufficient (0–4) | Missing or not working |

### 4 · Collaborative filtering — 15
| Level | Description |
|---|---|
| Excellent (13–15) | Memory-based **and** model-based CF; parameters (neighbours, factors, regularisation) chosen with a table; differences explained |
| Good (10–12) | One CF method with a justified parameter choice and clear results |
| Sufficient (7–9) | One CF method with default parameters, little interpretation |
| Insufficient (0–6) | Missing, wrong, or does not beat random |

### 5 · Hybrid recommender — 10
| Level | Description |
|---|---|
| Excellent (9–10) | Blind spot of the data named (new users, new items, popularity bias …); strategy chosen for it; a number shows the improvement **where it matters** (e.g. light users, coverage, new items) |
| Good (7–8) | Hybrid works and is compared with its parts; link to a blind spot weak |
| Sufficient (5–6) | Hybrid implemented without a clear reason or comparison |
| Insufficient (0–4) | Missing |

### 6 · Results, interpretation & explanations — 10
| Level | Description |
|---|---|
| Excellent (9–10) | One clear table with all methods; results by user group; trade-offs (precision vs. coverage) discussed; three explanations that are checked for plausibility |
| Good (7–8) | Complete results and three explanations; interpretation partly descriptive |
| Sufficient (5–6) | Results shown but not interpreted; explanations missing or generic |
| Insufficient (0–4) | Numbers without context, or numbers that cannot be reproduced |

### 7 · Production & responsible use — 5
| Level | Description |
|---|---|
| Excellent (5) | Pipeline sketch for the problem; cold-start and monitoring plan; one concrete risk with the relevant rule (DSA, AI Act or GDPR) and a mitigation |
| Good (4) | Pipeline and one risk; plan partly generic |
| Sufficient (2–3) | Generic slide that could fit any project |
| Insufficient (0–1) | Missing |

### 8 · Clarity, time, answers to questions — 10
| Level | Description |
|---|---|
| Excellent (9–10) | 15 minutes kept; every member presents and can answer questions about the whole project; slides readable (SRH template) |
| Good (7–8) | Small timing or slide issues; good answers |
| Sufficient (5–6) | Clearly over or under time, or some members cannot answer questions about their part |
| Insufficient (0–4) | Members missing or unable to explain the work |

## Report (20)

### 9 · Documentation, reproducibility, reflection — 20
| Level | Description |
|---|---|
| Excellent (18–20) | ~8 pages with the presentation structure; GitHub README explains how to get the data and run; *Restart & Run All* reproduces every number; honest reflection with who did what; complete appendix |
| Good (14–17) | Complete and reproducible; reflection or appendix short |
| Sufficient (10–13) | Report complete, but code does not run without fixes or numbers differ from the slides |
| Insufficient (0–9) | Missing parts, not reproducible, or no reflection |

## General rules

- All numbers in slides and report must come from the submitted code.
- Code from the labs and the starter notebook may be reused — say so in the README.
