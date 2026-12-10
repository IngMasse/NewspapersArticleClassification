# News Article Classification

Multi-class classification of news articles into **7 categories** from their title, body and metadata
(source, page rank, publication date). The task is evaluated with **macro-F1**, so the minority classes
count as much as the majority ones.

| id | category |
|---|---|
| 0 | International News |
| 1 | Business |
| 2 | Technology |
| 3 | Entertainment |
| 4 | Sports |
| 5 | General News |
| 6 | Health |

**Result:** macro-F1 **0.691** on the internal validation split, **0.702** on the public leaderboard.

## Approach

1. **Exploratory analysis**: the classes are imbalanced (*International News* is ~7× *Health*), a few sources
   publish most of the articles and are strongly tied to some categories, and raw timestamps are nearly unique.
   The day of the week is the only date feature kept.

   ![Class distribution](figures/class_distribution.png)

2. **Text preprocessing** of `title + title + article` (the title is repeated to give it more weight):
   HTML cleaning (keeping image `alt` text), encoding repair with `ftfy`, lowercasing and removal of
   non-alphanumeric characters, masking of numbers with a `<num>` token, Snowball stemming.

3. **Representation**: TF-IDF on unigrams and bigrams (sublinear TF, `min_df=5`, English stop words) with
   weighted one-hot blocks for the **source** (rare sources grouped as `Other`, weight 0.337)
   and the **day of the week** (weight 0.15).

4. **Weighted kNN**: cosine similarity, each neighbour votes with its *squared* similarity, and the
   class scores are rescaled by the square root of the balanced class weights. A cumulative sum over
   the sorted neighbours gives the predictions for every k ≤ 200 in one pass; the best value is
   **k = 103**.

   ![Confusion matrix](figures/confMatKNN.png)

The preprocessing notebook also contains two alternative models that were tested along the way:
an MLP on SVD-reduced TF-IDF with metadata features, and a LinearSVC on word and character n-grams.

## Repository structure

```
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb   # dataset exploration and plots
│   ├── 02_preprocessing.ipynb          # text cleaning, train/val split, date features (+ alternative models)
│   └── 03_knn_classification.ipynb     # grid search, validation and final predictions
├── figures/                            # plots used in this README
├── data/                               # datasets (not tracked)
├── results/                            # prediction files (not tracked)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
```

1. Put `development.csv` and `evaluation.csv` in `data/` (the datasets are not included in the repository).
2. Run the notebooks in order from the `notebooks/` folder:
   - `01_exploratory_analysis.ipynb` is optional and produces only plots;
   - `02_preprocessing.ipynb` writes `train_ready.csv`, `val_ready.csv` and `eval_ready.csv` to `data/`
     (the *Alternative models* section at the end is optional and needs `torch`);
   - `03_knn_classification.ipynb` writes `results/predictions.csv` (`Id`, `Predicted`).

Running the kNN notebook takes about a minute on a laptop CPU.
