#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model 1: Baseline fake-vs-real news classifier.

TF-IDF (top 5,000 unigram/bigram) features combined with handcrafted
linguistic features (punctuation, capitalization, sentiment, spelling
error rate, subject one-hot encoding), fed into a logistic regression
classifier. Outputs the four prediction buckets (TP/FP/TN/FN) used as
input to Part2_LR.py.
"""

from nltk.classify import NaiveBayesClassifier
from sklearn.linear_model import LogisticRegression
from nltk.classify.util import accuracy
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from nltk import ngrams
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from scipy.sparse import hstack, csr_matrix
import re
from textblob import TextBlob
from sklearn.preprocessing import OneHotEncoder
from spellchecker import SpellChecker

# load data
# Expects a cleaned, merged Kaggle + Liar2 dataset with columns:
# title, text, subject, label (see README "Data" section for sources/merge steps)
all_news = pd.read_csv('data/cleaned_dataset.csv')

len(all_news)

all_news.columns
all_news["text"] = all_news["title"] + " " + all_news["text"]

len(all_news)

np.random.seed(67)
all_news = all_news.sample(frac=1)
split = int(0.8 * len(all_news))
train = all_news.iloc[:split, :].copy()
test  = all_news.iloc[split:, :].copy()

# Feature Engineering
#Top 5000 n-grams (TF-IDF)
#Note CountVectorizer automatically tokenize and cleans 
'''
vectorizer = CountVectorizer(
    ngram_range=(1, 2),   # unigrams + bigrams
    max_features=5000 ,    # keep top 5000 most frequent
    #token_pattern=r"(?u)\b[\w'-]+\b"  #avoid "don't" → don, t
)
'''
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),   # unigrams + bigrams
    max_features=5000     # keep top 5000 most frequent
)
X_train = vectorizer.fit_transform(train["text"])
X_test = vectorizer.transform(test["text"])
'''
train = all_news.sample(frac=1, random_state=42).reset_index(drop=True)
test = all_news2.sample(frac=1, random_state=42).reset_index(drop=True)
X_train = vectorizer.fit_transform(all_news["text"])
X_test = vectorizer.transform(all_news2["text"])
X_train.shape
X_test.shape
'''

'''
Old version of feature extraction, loops through text each time apply is called
# spell check tool
spell = SpellChecker()

# Spelling features (replaces grammar_feats)
def get_spelling_rate(text):
    words = text.split()
    if not words:
        return 0
    return len(spell.unknown(words)) / len(words)
    
#More Features
def punct_feats(text_series):
    feats = pd.DataFrame()
    feats["exclamation"]=text_series.apply(lambda x: x.count("!"))
    feats["question"]=text_series.apply(lambda x: x.count("?"))
    feats["quote"]= text_series.apply(lambda x: x.count('"'))
    feats["ellipsis"]= text_series.apply(lambda x: x.count("..."))
    feats["caps_word_count"]= text_series.apply(lambda x: sum(1 for w in x.split() if w.isupper() and len(w) > 1))
    word_count= text_series.apply(lambda x: len(x.split()))
    feats["caps_ratio"]= feats["caps_word_count"] / word_count.replace(0, 1)
    feats["polarity"]= text_series.apply(lambda x: TextBlob(x).sentiment.polarity)
    feats["subjectivity"]= text_series.apply(lambda x: TextBlob(x).sentiment.subjectivity)
    #contains url should be a feature
    url_pattern = r'http\S+|www\.\S+'
    feats["url_count"] = text_series.apply(lambda x: len(re.findall(url_pattern, x)))
    # spelling error rates
    feats["spelling_error_rate"] = text_series.apply(get_spelling_rate)
    
    return csr_matrix(feats.values)
'''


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
        polarity    = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # Spelling once per text, reusing already-split words
        spelling_error_count = len(spell.unknown(words))
        spelling_rate =  spelling_error_count / word_count if word_count else 0

        caps = sum(1 for w in words if w.isupper() and len(w) > 1)

        rows.append({
            "exclamation":        text.count("!"),
            "question":           text.count("?"),
            "quote":              text.count('"'),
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



subject_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
X_train_subject = subject_encoder.fit_transform(train[["subject"]])
X_test_subject  = subject_encoder.transform(test[["subject"]])

X_train = hstack([X_train, punct_feats(train["text"]), X_train_subject])
X_test  = hstack([X_test,  punct_feats(test["text"]),  X_test_subject])

classifier = LogisticRegression(
    max_iter=1000,     # important (avoid convergence warning)
)

classifier.fit(X_train, train["label"])
predictions = classifier.predict(X_test)
true_labels = test["label"]
accuracy_score(true_labels, predictions)

cm = confusion_matrix(true_labels, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classifier.classes_)
disp.plot()

'''
#interpreating -Naiive Bayes
feature_names = vectorizer.get_feature_names_out()

extra_feature_names = [
    "exclamation", "question", "quote", "ellipsis",
    "caps_word_count", "caps_ratio","polarity","subjectivity"
]
all_features = np.concatenate([feature_names, extra_feature_names])

#get log probabilities
log_probs = classifier.feature_log_prob_
classes = classifier.classes_
print(classes)  # check order: ['fake', 'real']
#Top features per class
#Fake
fake_idx = list(classes).index('fake')
top_fake = np.argsort(log_probs[fake_idx])[::-1][:20]
for i in top_fake:
    print(feature_names[i], log_probs[fake_idx][i])
#Real
real_idx = list(classes).index('real')
top_real = np.argsort(log_probs[real_idx])[::-1][:20]
for i in top_real:
    print(feature_names[i], log_probs[real_idx][i])
#Most descriminating features
diff = log_probs[fake_idx] - log_probs[real_idx]
#Most FAKE-indicative features
top_fake_diff = np.argsort(diff)[::-1][:20]
for i in top_fake_diff:
    print(feature_names[i], diff[i])

#Most Real Indicative Features
top_real_diff = np.argsort(diff)[:20]
for i in top_real_diff:
    print(feature_names[i], diff[i])

#Turn to a table
df = pd.DataFrame({
    "feature": feature_names,
    "fake_score": log_probs[fake_idx],
    "real_score": log_probs[real_idx],
    "diff": diff
})
df.sort_values("diff", ascending=False).head(20)   # fake
df.sort_values("diff").head(20)                    # real
'''
#-------------------------------------------------------
#interpreting -Logistic Regression
feature_names = vectorizer.get_feature_names_out()
subject_feature_names = [f"subject_{c}" for c in subject_encoder.categories_[0]]
extra_feature_names = [
    "exclamation", "question", "quote", "ellipsis",
    "caps_word_count", "caps_ratio", "polarity", "subjectivity", "url_count",
    "spelling_error_count", "spelling_error_rate"
] + subject_feature_names
feature_names = list(feature_names)+ extra_feature_names
len(feature_names)

#get log probabilities
coefs = classifier.coef_[0]   # shape (n_features,)
classes = classifier.classes_
print(classes)  # check order: ['fake', 'real']
#Top features per class
#Fake-most negative weights
print("top fake")
top_fake = np.argsort(coefs)[:20]
for i in top_fake:
    print(feature_names[i], coefs[i])
#Real-most positive weights
print("top real")
top_real = np.argsort(coefs)[::-1][:20]
for i in top_real:
    print(feature_names[i], coefs[i])

#Turn to a table
df = pd.DataFrame({
    "feature": feature_names,
    "coef": coefs
})
df.sort_values("coef", ascending=False).head(20)   # real
df.sort_values("coef").head(20)                    # fake

#Extra feature
extra_coefs = []
for f in extra_feature_names:
    idx = feature_names.index(f)
    coef = classifier.coef_[0][idx]
    extra_coefs.append((f, coef))

coef_df = pd.DataFrame(extra_coefs, columns=["feature", "coefficient"])
print(coef_df)
#----------------------------------------------------------
# 3. Find misclassified articles
test = test.reset_index(drop=True)

false_positives = []
true_positives=[]
false_negatives = []
true_negatives = []

for i, (pred, true) in enumerate(zip(predictions, true_labels)):
    if pred == "fake" and true == "fake":
        true_positives.append(i)
    elif pred == "real" and true == "fake":
        false_negatives.append(i)
    elif pred == "fake" and true == "real":
        false_positives.append(i)
    elif pred == "real" and true == "real":
        true_negatives.append(i)

fp_articles = test.iloc[false_positives].copy()
tp_articles=test.iloc[true_positives].copy()
fn_articles = test.iloc[false_negatives].copy()
tn_articles = test.iloc[true_negatives].copy()


# no need for .str.join()

fp_articles.to_csv("false_positives.csv", index=False)
tp_articles.to_csv("true_positives.csv", index=False)
fn_articles.to_csv("false_negatives.csv", index=False)
tn_articles.to_csv("true_negatives.csv", index = False)



