from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import apply_tfidf


def train_model(df):

    X = df["Processed_Text"]

    y = df["Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    X_train_tfidf, X_test_tfidf, tfidf = apply_tfidf(X_train, X_test)

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train_tfidf, y_train)

    return model, tfidf, X_test_tfidf, y_test