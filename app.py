import streamlit as st
import pickle
import re

st.set_page_config(page_title="Sentiment Analyzer", page_icon="📝")


@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

def clean_text(text):
    text = re.sub(r'@[A-Za-z0-9]+', '', text)
    text = re.sub(r'https?:\/\/\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text.lower()

st.title("Sentiment Analysis Application")
st.write("Enter a sentence, and the machine learning model will predict if the sentiment is positive or negative.")

user_input = st.text_area("Enter your text here:")

if st.button("Predict Sentiment"):
    if user_input.strip():
        cleaned_input = clean_text(user_input)
        
        prediction = model.predict([cleaned_input])[0]
        
        if prediction == 1:
            st.success("This text has a **Positive** sentiment! ")
        else:
            st.error("This text has a **Negative** sentiment! ")
    else:
        st.warning("Please enter some text to analyze.")