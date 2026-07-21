from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions, average="weighted")

    recall = recall_score(y_test, predictions, average="weighted")

    f1 = f1_score(y_test, predictions, average="weighted")

    report = classification_report(y_test, predictions)

    matrix = confusion_matrix(y_test, predictions)

    return accuracy, precision, recall, f1, report, matrix