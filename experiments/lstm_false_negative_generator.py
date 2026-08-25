#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimental: word-level LSTM text generator trained on Model 1's false
negatives (fake articles that successfully evaded detection as real).

The idea: if a model can generate text that mimics the language patterns
of undetected fake news, it doubles as an informal adversarial-example
generator for stress-testing the classification pipeline.

Status: exploratory, not a finished model. Tokenization is whitespace +
punctuation aware (improved from the original whitespace-only split),
and each article is treated as its own sequence so training windows
never blend the end of one article into the start of the next. Still
limited by a small corpus (false negatives are a minority class within
an already-imbalanced test set) and no pretrained embeddings — GloVe
or similar would likely help a lot here and is a natural next step.

Run after Part_1_LR_with_Subject.py, which produces false_negatives.csv.
"""

import re

import numpy as np
import pandas as pd
import tensorflow as tf

SEQ_LENGTH = 5
EPOCHS = 32
BATCH_SIZE = 32

# 1. Load data
false_negatives = pd.read_csv("false_negatives.csv")
articles = false_negatives["text"].tolist()

# 2. Tokenize — split words and punctuation into separate tokens instead
#    of leaving punctuation glued to the preceding word (e.g. "news."
#    and "news" no longer count as different vocabulary entries).
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


tokenized_articles = [tokenize(a) for a in articles]

# 3. Vocabulary (built across all articles)
all_words = [w for article in tokenized_articles for w in article]
vocab = ["<PAD>"] + sorted(set(all_words))
vocab_size = len(vocab)
word2idx = {w: i for i, w in enumerate(vocab)}
idx2word = np.array(vocab)

# 4. Sliding-window sequences, kept within each article's own boundaries
#    so no training example spans the transition between two unrelated
#    articles.
inputs, targets = [], []
for article in tokenized_articles:
    ids = [word2idx[w] for w in article]
    for i in range(len(ids) - SEQ_LENGTH):
        inputs.append(ids[i:i + SEQ_LENGTH])
        targets.append(ids[i + 1:i + SEQ_LENGTH + 1])

inputs = np.array(inputs)
targets = np.array(targets)

# 5. Build LSTM model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(vocab_size, 32),
    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.Dense(vocab_size, activation='softmax')
])
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')

# 6. Train
model.fit(inputs, targets, epochs=EPOCHS, batch_size=BATCH_SIZE)


# 7. Generate
def generate(seed_text, num_words=20):
    ipt = [word2idx.get(w, 0) for w in tokenize(seed_text)]
    ipt = tf.expand_dims(ipt, 0)
    result = []
    for _ in range(num_words):
        pred = model(ipt, training=False)[:, -1, :]
        probs = pred.numpy()[0]
        next_id = np.random.choice(len(probs), p=probs)
        result.append(idx2word[next_id])
        ipt = tf.concat([ipt[:, 1:], tf.expand_dims([next_id], 0)], axis=1)
    return seed_text + " " + " ".join(result)


print(generate("breaking news"))
