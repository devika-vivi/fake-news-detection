# Classifying Misinformation: A Two-Model Approach to Fake News Detection

A two-stage logistic regression pipeline for fake news detection that goes beyond a single
accuracy number — the second stage is trained specifically on the *first* model's mistakes,
to surface what separates genuinely fake articles from real articles that merely resemble
fake ones (and vice versa).

> Originally built as a text analytics course project. Republished here as a personal
> portfolio piece.

## Table of contents

- [Research questions](#research-questions)
- [Approach](#approach)
- [Data](#data)
- [Results](#results)
- [Key findings](#key-findings)
- [Limitations](#limitations)
- [Experiments](#experiments)
- [Repo structure](#repo-structure)
- [Tech stack](#tech-stack)
- [How to run](#how-to-run)

## Research questions

1. What linguistic and structural features most strongly distinguish fake from real news
   at the surface level?
2. Within each prediction class, what subtler features distinguish correctly classified
   articles from misclassifications — and what does that reveal about how fake news evades
   detection, and how real news gets wrongly flagged?

## Approach

**Model 1 — Baseline classifier.** Logistic regression on TF-IDF unigram/bigram features
(top 5,000) plus 11 handcrafted linguistic features (capitalization ratio, punctuation
counts, sentiment polarity/subjectivity, spelling error rate, URL count, subject category).
Trained on ~60k articles (80/20 split). **92.1% accuracy.**

![Model 1 confusion matrix](images/model1_confusion_matrix.png)

**SHAP validation.** An equivalent neural network was trained on the same features and
analyzed with SHAP to independently check *where* in the article Model 1's decision signal
actually comes from. The result: predictive signal is almost entirely front-loaded in the
headline and first ~150 tokens — Model 1 is reading the byline, not the article.

![SHAP mean value by token position](images/shap_token_position.png)

**Model 2 — Error-analysis sub-classifiers.** Model 1's predictions are split into two
pools — articles it flagged as fake, and articles it flagged as real. A separate logistic
regression is trained on each pool, predicting not real-vs-fake but *whether Model 1 was
right*:

- **Model 2A** (fake-flagged pool): true positive vs. false positive
- **Model 2B** (real-flagged pool): true negative vs. false negative

Both use `class_weight='balanced'` since correct/incorrect is itself imbalanced within
each pool.

<table>
<tr>
<td><img src="images/model2a_confusion_matrix.png" alt="Model 2A confusion matrix"/></td>
<td><img src="images/model2b_confusion_matrix.png" alt="Model 2B confusion matrix"/></td>
</tr>
</table>

## Data

| Source | Size | Notes |
|---|---|---|
| [Kaggle Fake News Dataset](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets) (Yetim, 2023) | ~40k articles | Sourced primarily from Reuters and similar mainstream outlets |
| [Liar2](https://github.com/chengxuphd/liar2) (Cheng, 2024) | ~22k statements | Fact-checker-annotated; 6-point scale collapsed to binary (≤2 = fake, ≥3 = real) |

Preprocessing: column alignment across the two schemas, `subject` and `date` columns
dropped (large class imbalance / label sparsity respectively — see paper for detail),
duplicates removed, sets concatenated. The merged, cleaned dataset itself isn't included
in this repo (see `.gitignore`) — download the sources above and run the merge steps to
reproduce `data/cleaned_dataset.csv`.

## Results

| Model | Task | Accuracy | Minority-class recall |
|---|---|---|---|
| Model 1 | Fake vs. real | **92.1%** | — |
| Model 2A | TP vs. FP (within fake-flagged pool) | 80.5% | 79% |
| Model 2B | TN vs. FN (within real-flagged pool) | 80.4% | 79% |

## Key findings

- **Model 1 reads the byline, not the article.** SHAP analysis shows predictive signal is
  almost entirely front-loaded in the headline and opening tokens, decaying to near-zero
  by roughly token position 150.
- **Publication style, not truthfulness, drives the baseline model.** Terms like "Reuters,"
  "Washington Post," and formal attribution phrasing are the strongest real-news signals —
  meaning the model learned "sounds like a wire service" rather than anything about factual
  accuracy. A real limitation: independent or unconventional (but legitimate) sources are
  more likely to be penalized for not sounding like mainstream news.
- **Fake news that evades detection looks different from fake news that gets caught.**
  Model 2B shows fake articles using measured, policy-specific language and avoiding
  sensationalist punctuation are the ones that successfully slip past Model 1 as "real."
- **Some handcrafted features behaved counterintuitively.** Higher spelling error rates and
  more ellipses were associated with *real* news — likely reflecting natural, conversational
  journalism (interviews, opinion pieces) rather than templated fake-news content.

## Limitations

- Both datasets are English-language and U.S.-centric; findings may not generalize to
  other languages, cultures, or misinformation domains (e.g. health, financial fraud).
- Liar2's binary label was collapsed from a 6-point fact-checker scale — articles near the
  category boundary get hard labels that may not reflect real ambiguity.
- Logistic regression assumes linear separability and can't capture nonlinear feature
  interactions a deeper model might find.
- Both datasets are static snapshots — fake news' linguistic fingerprints will shift as
  producers adapt, even as reported accuracy stays frozen.
- Model 2A/2B are diagnostic, not integrated into a final prediction. Combining both into
  one improved end-to-end classifier is a natural next step, not yet implemented here.

## Experiments

**`experiments/lstm_false_negative_generator.py`** — exploratory, not a finished model.
A word-level LSTM trained on Model 1's false negatives (fake articles that successfully
evaded detection as real), to see what fake-sounding-but-undetected language actually
looks like when a model tries to generate more of it. In effect, an informal
adversarial-example generator for stress-testing the classification pipeline.

Known limitations: the false-negative pool is a small corpus (a minority class within an
already-imbalanced test set), word-level tokenization with no pretrained embeddings is a
tough setup for a corpus this size, and generated output is unpolished as a result.
Pretrained embeddings (GloVe or similar) would be the natural next step if this were
pursued further.

## Repo structure

```
.
├── Part_1_LR_with_Subject.py   # Model 1: baseline TF-IDF + engineered-feature classifier
├── Part2_LR.py                  # Model 2A/2B: error-analysis sub-classifiers
├── experiments/
│   └── lstm_false_negative_generator.py   # Exploratory LSTM text generator (see Experiments)
├── images/                      # Figures referenced in this README
├── requirements.txt
├── .gitignore
└── README.md
```

## Tech stack

Python · scikit-learn (LogisticRegression, TF-IDF) · pandas / numpy · TextBlob (sentiment)
· pyspellchecker · SHAP · matplotlib / matplotlib-venn

## How to run

```bash
pip install -r requirements.txt

# 1. Place your cleaned, merged dataset at data/cleaned_dataset.csv
#    (columns: title, text, subject, label — see Data section above)

python Part_1_LR_with_Subject.py   # trains Model 1, writes TP/FP/TN/FN CSVs
python Part2_LR.py                  # trains Model 2A/2B on Model 1's output
```
