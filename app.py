import streamlit as st
import joblib
import re
import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

nltk.download('wordnet')
nltk.download('stopwords')

# Load saved model and vectorizer
model = joblib.load("resume_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# List of key skills to highlight
KEY_SKILLS = [
    "python", "sql", "data analysis", "machine learning", "nlp", 
    "deep learning", "excel", "tableau", "communication", "marketing", 
    "hr", "payroll", "recruitment", "benefits", "employee relations"
]

def clean_text(text):
    text = re.sub(r'<.*?>', ' ', str(text))
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = " ".join(lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words)
    return text

def highlight_skills(text):
    text_lower = text.lower()
    present = [skill for skill in KEY_SKILLS if skill in text_lower]
    missing = [skill for skill in KEY_SKILLS if skill not in text_lower]
    return present, missing

st.title("🤖 AI Resume Screening System with Skill Highlighting")
st.write("Paste a resume or upload a CSV file to predict job categories and see skill matches.")

# --- Option 1: Single Resume ---
st.subheader("🔹 Single Resume Prediction")
user_input = st.text_area("Paste Resume Text Here")

if st.button("Predict Single Resume"):
    if user_input.strip() == "":
        st.warning("⚠️ Please paste resume text to predict.")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        # Skill highlighting
        present_skills, missing_skills = highlight_skills(user_input)

        st.success(f"✅ Predicted Category: **{prediction}**")
        st.write(f"**Skills Found:** {', '.join(present_skills) if present_skills else 'None'}")
        st.write(f"**Skills Missing:** {', '.join(missing_skills) if missing_skills else 'None'}")

# --- Option 2: Bulk CSV Upload ---
st.subheader("🔹 Bulk CSV Upload")
uploaded_file = st.file_uploader("Upload Resume CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    if 'Resume_str' not in df.columns:
        st.error("⚠️ CSV must have a column named 'Resume_str'.")
    else:
        predictions = []
        skills_found = []
        skills_missing = []

        for resume in df['Resume_str']:
            cleaned = clean_text(resume)
            vector = vectorizer.transform([cleaned])
            pred = model.predict(vector)[0]
            predictions.append(pred)

            present, missing = highlight_skills(resume)
            skills_found.append(", ".join(present))
            skills_missing.append(", ".join(missing))

        df['Predicted_Category'] = predictions
        df['Skills_Found'] = skills_found
        df['Skills_Missing'] = skills_missing

        st.success("✅ Predictions and skill matching completed!")
        st.dataframe(df[['Resume_str', 'Predicted_Category', 'Skills_Found', 'Skills_Missing']])
