from sklearn.feature_extraction.text import TfidfVectorizer


def apply_tfidf(train_text, test_text):
    tfidf = TfidfVectorizer()

    X_train = tfidf.fit_transform(train_text)

    X_test = tfidf.transform(test_text)

    return X_train, X_test, tfidf