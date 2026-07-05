# SMS Spam Classifier (NLP Practice)

A simple Python implementation of text preprocessing and feature extraction using **TF-IDF Vectorizer** and **N-Grams** for SMS Spam Detection.

## Features & Workflow
1. **Text Preprocessing:** Regex cleaning (keeping only alphabets), lowercasing, and tokenization.
2. **Lemmatization:** Reducing words to their base form using NLTK's `WordNetLemmatizer` while removing stopwords.
3. **TF-IDF Vectorization:** Converting text into numerical weights with `max_features=2500`.
4. **N-Grams Integration:** Using `ngram_range=(1,2)` to capture both individual words (Unigrams) and word pairs (Bigrams) like *"cash prize"*.

## Tech Stack
* Python 3
* Scikit-Learn (`TfidfVectorizer`)
* NLTK
* Pandas & NumPy

##Quick Code Snippet
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Vectorizing text with Unigrams + Bigrams
tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2))
X = tfidf.fit_transform(corpus).toarray()