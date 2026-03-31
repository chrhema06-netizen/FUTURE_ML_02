import streamlit as st
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Text cleaning function
# -------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# -------------------------------
# Load dataset
# -------------------------------
df = pd.read_csv("cleaned_customer_support_tickets.csv")

# Clean text
df['clean_text'] = df['Ticket_Text'].apply(clean_text)

# Features & labels
X = df['clean_text']
y_category = df['Category']
y_priority = df['Priority']

# Train-test split
X_train, X_test, y_cat_train, y_cat_test = train_test_split(X, y_category, test_size=0.2, random_state=42)
_, _, y_pri_train, y_pri_test = train_test_split(X, y_priority, test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

# Train models
cat_model = LogisticRegression(max_iter=500)
cat_model.fit(X_train_vec, y_cat_train)

pri_model = LogisticRegression(max_iter=500)
pri_model.fit(X_train_vec, y_pri_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📩 Customer Support Ticket Classifier")

st.write("Enter a support ticket below 👇")

user_input = st.text_area("Ticket_Text")

from sklearn.metrics.pairwise import cosine_similarity

if st.button("Search Tickets"):
    if user_input:
        cleaned = clean_text(user_input)
        input_vec = vectorizer.transform([cleaned])

        dataset_vec = vectorizer.transform(df['clean_text'])

        similarity = cosine_similarity(input_vec, dataset_vec)

        top_indices = similarity[0].argsort()[-5:][::-1]

        results = df.iloc[top_indices]

        st.success("Top matching tickets:")

        st.dataframe(results[['Ticket_Text', 'Category', 'Priority']])
    else:
        st.error("Please enter a reason")