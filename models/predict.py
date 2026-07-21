def predict_ticket(model, tfidf, text):

    text_vector = tfidf.transform([text])

    prediction = model.predict(text_vector)[0]

    confidence = model.predict_proba(text_vector).max() * 100

    if confidence < 60:
        status = "Needs Human Review"
    else:
        status = "Auto Assigned"

    return prediction, confidence, status
