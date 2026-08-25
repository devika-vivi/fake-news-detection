#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model 2A/2B: Error-analysis sub-classifiers.

Takes Model 1's four prediction buckets (true/false positives and
negatives) and trains two separate logistic regression classifiers:
Model 2A predicts TP vs. FP within the "flagged as fake" pool, and
Model 2B predicts TN vs. FN within the "flagged as real" pool. Surfaces
which features distinguish genuinely correct predictions from Model 1's
mistakes. Run after Part_1_LR_with_Subject.py, which produces the
false_positives.csv / true_positives.csv / false_negatives.csv /
true_negatives.csv files this script reads.
"""

import pandas as pd
import numpy as np
import regex as re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from scipy.sparse import hstack, csr_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import OneHotEncoder

from textblob import TextBlob
from spellchecker import SpellChecker

# load data
fp = pd.read_csv("false_positives.csv")
tp = pd.read_csv("true_positives.csv")
fn = pd.read_csv("false_negatives.csv")
tn = pd.read_csv("true_negatives.csv")


# correct prediction = 1, error = 0
tp['model1 pred'] = 1
fp['model1 pred'] = 0
tn['model1 pred'] = 1
fn['model1 pred'] = 0

all_positive = pd.concat([tp, fp], ignore_index=True)
all_negative = pd.concat([tn, fn], ignore_index=True)

# randomization + train test split
np.random.seed(67)
all_positive = all_positive.sample(frac=1)
all_negative = all_negative.sample(frac=1)
split_p = int(0.8 * len(all_positive))
split_n = int(0.8 * len(all_negative))

train_p = all_positive.iloc[:split_p, :].copy()
test_p = all_positive.iloc[split_p:, :].copy()

train_n = all_negative.iloc[:split_n, :].copy()
test_n = all_negative.iloc[split_n:, :].copy()


# Feature Engineering (same base + new features)
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),   # unigrams + bigrams
    max_features=5000     # keep top 5000 most frequent
)

# fit once on all training data
vectorizer.fit(pd.concat([train_p, train_n])['text'])

# transform subsets separately
X_pos_train = vectorizer.transform(train_p['text'])
X_pos_test = vectorizer.transform(test_p['text'])
X_neg_train = vectorizer.transform(train_n['text'])
X_neg_test = vectorizer.transform(test_n['text'])


# created features
spell = SpellChecker()


def punct_feats(text_series):
    url_pattern = re.compile(r'http\S+|www\.\S+')

    # loop through text only once
    rows = []
    for text in text_series:
        words = text.split()
        word_count = len(words)

        # TextBlob once per text
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Spelling once per text, reusing already-split words
        spelling_error_count = len(spell.unknown(words))
        spelling_rate = spelling_error_count / word_count if word_count else 0

        caps = sum(1 for w in words if w.isupper() and len(w) > 1)

        rows.append({
            "exclamation_count":        text.count("!"),
            "question_count":           text.count("?"),
            "quote_count":              text.count('"'),
            "ellipsis":           text.count("..."),
            "caps_word_count":    caps,
            "caps_ratio":         caps / word_count if word_count else 0,
            "polarity":           polarity,
            "subjectivity":       subjectivity,
            "url_count":          len(url_pattern.findall(text)),
            "spelling_error_count": spelling_error_count,
            "spelling_error_rate": spelling_rate,
        })

    return csr_matrix(pd.DataFrame(rows).values)


# train encoder once on all testing data
subject_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
subject_encoder.fit(pd.concat([train_p, train_n])[["subject"]])


# transofrm each subset separately
X_train_subject_p = subject_encoder.transform(train_p[["subject"]])
X_train_subject_n = subject_encoder.transform(train_n[["subject"]])

# transform test subsets separately
X_test_subject_p = subject_encoder.transform(test_p[["subject"]])
X_test_subject_n = subject_encoder.transform(test_n[["subject"]])


# data with full feature set
X_train_p = hstack([X_pos_train, punct_feats(
    train_p["text"]), X_train_subject_p])
X_test_p = hstack([X_pos_test,  punct_feats(
    test_p["text"]),  X_test_subject_p])

X_train_n = hstack([X_neg_train, punct_feats(
    train_n['text']), X_train_subject_n])
X_test_n = hstack([X_neg_test, punct_feats(test_n['text']), X_test_subject_n])


classifier_pos = LogisticRegression(
    max_iter=1000,     # important (avoid convergence warning)
    class_weight='balanced'  # gives weight to handle class imbalances
)

classifier_neg = LogisticRegression(
    max_iter=1000,     # important (avoid convergence warning)
    class_weight='balanced'  # gives weight to handle class imbalances
)

classifier_pos.fit(X_train_p, train_p["model1 pred"])
classifier_neg.fit(X_train_n, train_n['model1 pred'])


# Positive classifier evaluation
predictions_p = classifier_pos.predict(X_test_p)
true_labels_p = test_p["model1 pred"]
print(f"Accuracy (pos): {accuracy_score(true_labels_p, predictions_p):.4f}")
cm_p = confusion_matrix(true_labels_p, predictions_p)
disp_p = ConfusionMatrixDisplay(
    confusion_matrix=cm_p,
    display_labels=["FP", "TP"]
)
disp_p.plot()

# Negative classifier evaluation
predictions_n = classifier_neg.predict(X_test_n)
true_labels_n = test_n["model1 pred"]
print(f"Accuracy (neg): {accuracy_score(true_labels_n, predictions_n):.4f}")
cm_n = confusion_matrix(true_labels_n, predictions_n)
disp_n = ConfusionMatrixDisplay(
    confusion_matrix=cm_n,
    display_labels=["FN", "TN"]
)
disp_n.plot()


# analysis of model coefficients
# ── Shared feature names ──────────────────────────────────────
tfidf_feature_names = list(vectorizer.get_feature_names_out())
subject_feature_names = [f"subject_{
    c}" for c in subject_encoder.categories_[0]]
extra_feature_names = [
    "exclamation_count", "question_count", "quote_count", "ellipsis",
    "caps_word_count", "caps_ratio", "polarity", "subjectivity", "url_count",
    "spelling_error_count", "spelling_error_rate"
]
all_feature_names = tfidf_feature_names + \
    extra_feature_names + subject_feature_names

# ── Positive classifier (Model 1 predicted REAL) ──────────────
# Positive coef → pushes toward TP (real news Model 1 correctly identified)
# Negative coef → pushes toward FP (fake news that fooled Model 1 into calling it real)
coefs_p = classifier_pos.coef_[0]
coef_df_p = pd.DataFrame({
    "feature": all_feature_names,
    "coef": coefs_p
}).sort_values("coef", ascending=False).reset_index(drop=True)

tfidf_coefs_p = coef_df_p[coef_df_p["feature"].isin(tfidf_feature_names)]
print("=" * 60)
print("TOP N-GRAM FEATURES — FAKE NEWS CORRECTLY IDENTIFIED (TP drivers)")
print("These words/phrases are genuine signals of fake news")
print("=" * 60)
print(tfidf_coefs_p.head(20).to_string(index=False))
print("\n" + "=" * 60)
print("TOP N-GRAM FEATURES — REAL NEWS WRONGLY FLAGGED AS FAKE (FP drivers)")
print("These words/phrases make real news look suspicious to Model 1")
print("=" * 60)
print(tfidf_coefs_p.tail(20).iloc[::-1].to_string(index=False))

extra_coefs_p = coef_df_p[coef_df_p["feature"].isin(
    extra_feature_names + subject_feature_names)].copy()
print("\n" + "=" * 60)
print("HANDCRAFTED FEATURE COEFFICIENTS — POSITIVE CLASSIFIER")
print("Positive → genuine fake signal | Negative → real-flagged-as-fake signal")
print("=" * 60)
print(extra_coefs_p.sort_values("coef", ascending=False).to_string(index=False))


# ── Negative classifier (Model 1 predicted FAKE) ─────────────
# Positive coef → pushes toward TP (fake news Model 1 correctly identified)
# Negative coef → pushes toward FP (real news that Model 1 incorrectly called fake)
coefs_n = classifier_neg.coef_[0]
coef_df_n = pd.DataFrame({
    "feature": all_feature_names,
    "coef": coefs_n
}).sort_values("coef", ascending=False).reset_index(drop=True)

tfidf_coefs_n = coef_df_n[coef_df_n["feature"].isin(tfidf_feature_names)]
print("=" * 60)
print("TOP N-GRAM FEATURES — REAL NEWS CORRECTLY IDENTIFIED (TN drivers)")
print("These words/phrases are genuine signals of real news")
print("=" * 60)
print(tfidf_coefs_n.head(20).to_string(index=False))
print("\n" + "=" * 60)
print("TOP N-GRAM FEATURES — FAKE NEWS THAT FOOLED MODEL 1 (FN drivers)")
print("These words/phrases help fake news disguise itself as real")
print("=" * 60)
print(tfidf_coefs_n.tail(20).iloc[::-1].to_string(index=False))

extra_coefs_n = coef_df_n[coef_df_n["feature"].isin(
    extra_feature_names + subject_feature_names)].copy()
print("\n" + "=" * 60)
print("HANDCRAFTED FEATURE COEFFICIENTS — NEGATIVE CLASSIFIER")
print("Positive → genuine real signal | Negative → fake-disguised-as-real signal")
print("=" * 60)
print(extra_coefs_n.sort_values("coef", ascending=False).to_string(index=False))
