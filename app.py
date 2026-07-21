import streamlit as st

from src.data_ingestion import load_data
from src.data_preprocessing import preprocess_text
from src.stopword_removal import remove_stopwords
from src.lemmatization import lemmatize_text

from models.train_model import train_model
from models.evaluate_model import evaluate_model
from models.predict import predict_ticket


df = load_data("data/raw/data.csv")


df["Processed_Text"] = df["Text"].apply(preprocess_text)
df["Processed_Text"] = df["Processed_Text"].apply(remove_stopwords)
df["Processed_Text"] = df["Processed_Text"].apply(lemmatize_text)


# Train Model
model, tfidf, X_test, y_test = train_model(df)


# Streamlit UI
st.title("Support Ticket Classification System")

st.write("Enter the support ticket details below.")

subject = st.text_input("Subject")

body = st.text_area("Body")

if st.button("Predict Category"):

    text = subject + " " + body

    text = preprocess_text(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)

    prediction, confidence, status = predict_ticket(model, tfidf, text)

    st.success(f"Predicted Category : {prediction}")

    st.info(f"Confidence : {confidence:.2f}%")

    st.warning(f"Status : {status}")


if st.checkbox("Show Model Evaluation"):

    accuracy, precision, recall, f1, report, matrix = evaluate_model(model, X_test, y_test)

    st.write("Accuracy:", accuracy)
    st.write("Precision:", precision)
    st.write("Recall:", recall)
    st.write("F1 Score:", f1)
    st.text(report)
    st.write(matrix)