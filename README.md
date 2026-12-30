# Text Analytics and SMS Spam Detection

A university group project in two parts: basic text analytics techniques, and a comparison of four classifiers that label SMS messages as ham (legitimate) or spam.

## Part B: SMS spam detection

The data is the [SMS Spam Collection](https://doi.org/10.24432/C5CC84) (Almeida and Hidalgo, 2011). It has 5,574 messages. After duplicates were removed, 5,171 remained: 4,518 ham and 653 spam.

**Method:** stratified 70/30 split, bag-of-words features without English stop words, and grid search with five-fold stratified cross-validation, scored by weighted F1. Each fold builds its vocabulary from its own training messages. The best model is the one with the highest cross-validation score; the test set is used only for the final report.

Results of the tuned models, in order of cross-validation score. All other columns are for the 1,552 test messages, 196 of them spam:

| Model | Cross-validation weighted F1 | Accuracy | Weighted F1 | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|---|---|---|
| **Multinomial Naive Bayes** (chosen) | 0.984 | 0.982 | 0.982 | 0.96 | 0.90 | 0.93 |
| Logistic Regression | 0.982 | 0.983 | 0.983 | 0.99 | 0.88 | 0.93 |
| Linear SVC | 0.981 | 0.981 | 0.981 | 0.99 | 0.86 | 0.92 |
| Random Forest | 0.978 | 0.985 | 0.985 | 0.99 | 0.89 | 0.94 |

Multinomial Naive Bayes is the chosen model. On the test set it caught 176 of the 196 spam messages, the most of the four models, but it also flagged eight legitimate messages as spam, the most of the four.

The four models are very close, so these results do not show a clear winner. Random Forest had the lowest cross-validation score but the highest test score: it caught 174 spam messages and flagged one legitimate message. It was not chosen, because picking a model by its test score would make that score unreliable.

| | |
|---|---|
| ![Bar chart of 4,518 ham and 653 spam messages](docs/images/class_distribution.png) | ![Confusion matrix of Multinomial Naive Bayes: 1,348 ham and 176 spam correct, 8 ham and 20 spam wrong](docs/images/confusion_matrix.png) |

## Part A: text analytics techniques

| File in `part_a/` | Topic | Author |
|---|---|---|
| `q1_tokenization.py` | `split()`, regular expression and NLTK tokenizers, stop words and punctuation | Rowaida A. T. Shakshak |
| `q2_stemming.py` | Regex, Porter and Lancaster stemmers | Saeid Abdulbasit Saeid Jummah |
| `q3_pos_tagging.py` | NLTK, TextBlob and regex part-of-speech taggers, and chunk parsing | Omar Mohamed Taha Aly |
| `q4_sentence_probability.py` | Bigram sentence probability, with and without add-one smoothing | Mohammed Hasan Abbod Al-Ammari |
| `q5_wordpiece_tokenizer.py` | BERT WordPiece tokenizer | Rowaida A. T. Shakshak |
| `q5_spacy_tokenizer.py` | spaCy tokenizer | Saeid Abdulbasit Saeid Jummah |
| `q5_wordpunct_tokenizer.py` | NLTK WordPunct tokenizer | Omar Mohamed Taha Aly |
| `q5_textblob_tokenizer.py` | TextBlob tokenizer | Mohammed Hasan Abbod Al-Ammari |

Part B is the work of the whole group.

## Run it

```
pip install -r requirements.txt
```

**Part A:** run each script from inside `part_a/`, for example `python q2_stemming.py`. The scripts download the NLTK or BERT files they need the first time.

**Part B:** download the dataset from the link above, save the `SMSSpamCollection` file as `part_b/SMSSpamCollection.csv`, then run `python spam_classification.py` from inside `part_b/`.

## Reference

Almeida, T. A. and Hidalgo, J. M. G. (2011). SMS Spam Collection. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
