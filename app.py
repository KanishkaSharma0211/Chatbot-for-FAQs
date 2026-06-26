import streamlit as st
from faq_data import faq_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Title
st.title("FAQ Chatbot 🤖")

# Extract questions and answers
questions = [item["question"] for item in faq_data]
answers = [item["answer"] for item in faq_data]

# Convert text to vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# User input
user_input = st.text_input("Ask a question:")

if user_input:
    # Convert user question to vector
    user_vector = vectorizer.transform([user_input])

    # Compute similarity
    similarities = cosine_similarity(user_vector, question_vectors)

    # Get best match
    best_match_index = similarities.argmax()

    # Show answer
    st.write("💬 Answer:", answers[best_match_index])