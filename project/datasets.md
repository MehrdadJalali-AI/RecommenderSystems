# Exam Project — Choosing Your Dataset

Every group uses **its own** dataset. MovieLens is **not** accepted (it is the course's lab dataset).

## Checklist — your dataset must pass all of these

- [ ] user–item **interactions** (ratings, clicks, plays, purchases, likes …)
- [ ] at least **500 users**, **500 items**, **10,000 interactions** after cleaning
- [ ] a **timestamp** or order for every interaction
- [ ] **item information** for content-based recommendation (categories, tags, text …)
- [ ] an **open licence** or terms that allow educational use — read them and cite the source
- [ ] **real data** — no synthetic or generated data
- [ ] fits your computer: if the dataset is huge, take a well-defined subset (one category, one year, the most active users) and say so

## Ideas

| Domain | Dataset | Interactions | Item information | Notes |
|---|---|---|---|---|
| Books | [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) | ratings 1–5, “to read” | authors, year, tags / shelves | ~6 M ratings: sample users. Ratings are sorted by time but have no timestamp column — use the row order as time |
| Products | [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) | ratings + review text, with timestamps | titles, descriptions, categories, price | choose **one small category** (e.g. Digital Music, Gift Cards) |
| Recipes | [Food.com recipes and interactions](https://cseweb.ucsd.edu/~jmcauley/datasets.html) | ratings + reviews with dates, 2000–2018 | ingredients, tags, steps, nutrition | sample active users |
| News | [MIND (Microsoft News)](https://msnews.github.io/) | clicks in impression logs | title, abstract, category | use **MIND-small**; turn the click histories into user–item rows |
| Short videos | [KuaiRec](https://kuairec.com/) | watch ratio for 1,411 users × 3,327 videos (small matrix fully observed) | video features, captions | define “liked” from the watch ratio |
| Music | [Last.fm HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) | artist play counts, tagging times | user-assigned tags | play counts have no time — use the timestamped tag assignments as interactions |
| Games, books, streaming … | [UCSD recommender datasets](https://cseweb.ucsd.edu/~jmcauley/datasets.html) | Steam, Goodreads, Twitch and more | depends on the dataset | many are large — take a subset |

**Scientific data is welcome too** (see Chapter 1, *Recommenders in science*): materials, drug–target or gene–disease data can be a recommendation problem. Many such datasets have **no time order** — check the list above and ask the lecturer before you commit to one.

Other places to search: [Kaggle datasets](https://www.kaggle.com/datasets?search=recommendation), [Hugging Face datasets](https://huggingface.co/datasets?search=recommendation), [Zenodo](https://zenodo.org/), [UCI](https://archive.ics.uci.edu/). Always cite the **original** source and licence.

## Turning your data into the starter format

The [starter notebook](starter/Project_Starter.ipynb) needs:

- one **interactions** table with a user column, an item column, a value (rating, count or 1) and a time column
- one **items** table with the item id, a display name and one or more text/category columns

```python
# example: MIND click histories → user–item rows with a time
rows = []
for _, r in behaviors.iterrows():
    for item in str(r["history"]).split():
        rows.append((r["user"], item, 1, r["time"]))
interactions = pd.DataFrame(rows, columns=["user", "item", "value", "time"]).drop_duplicates(["user", "item"])
```

[← Back to the project brief](README.md)
