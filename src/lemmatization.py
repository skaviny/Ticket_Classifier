import nltk

from nltk.stem import WordNetLemmatizer

nltk.download("wordnet")

lemmatizer = WordNetLemmatizer()


def lemmatize_text(text):

    words = text.split()

    lemmatized_words = []

    for word in words:

        lemmatized_words.append(lemmatizer.lemmatize(word))

    return " ".join(lemmatized_words)