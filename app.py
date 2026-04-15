import streamlit as st
import joblib
import re
import pandas as pd
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import nltk

try:
    stopwords.words('english')
except:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('wordnet')

# Load saved model and vectorizer
model = joblib.load("resume_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# List of key skills
KEY_SKILLS = [
    "python", "sql", "data analysis", "machine learning", "nlp", 
    "deep learning", "excel", "tableau", "communication", "marketing", 
    "hr", "payroll", "recruitment", "benefits", "employee relations"
]

# -------- TEXT CLEANING --------
def clean_text(text):
    text = re.sub(r'<.*?>', ' ', str(text))
    text = re.sub(r'[^a-zA-Z0-9]', ' ', text)  # improved
    text = text.lower()
    text = " ".join(
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words
    )
    return text

# -------- SKILL MATCHING --------
def highlight_skills(text):
    text_lower = text.lower()
    present = [skill for skill in KEY_SKILLS if skill in text_lower]
    missing = [skill for skill in KEY_SKILLS if skill not in text_lower]
    
    # Match score
    match_score = (len(present) / len(KEY_SKILLS)) * 100
    
    return present, missing, match_score

# -------- UI --------
st.title("🤖 AI Resume Screening System")
st.write("Upload or paste a resume to predict job role and analyze skills.")

# -------- SINGLE RESUME --------
st.subheader("🔹 Single Resume Prediction")
user_input = st.text_area("Paste Resume Text Here")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please paste resume text.")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)[0]

        # Confidence score
        try:
            probs = model.predict_proba(vector)
            confidence = max(probs[0]) * 100
        except:
            confidence = None

        # Skills
        present_skills, missing_skills, match_score = highlight_skills(user_input)

        # -------- OUTPUT --------
        st.success(f"✅ Predicted Category: **{prediction}**")

        if confidence:
            st.write(f"🎯 Confidence: **{confidence:.2f}%**")

        st.write(f"📊 Skill Match Score: **{match_score:.1f}%**")
        st.progress(int(match_score))

        st.write("### ✅ Skills Found")
        st.write(", ".join(present_skills) if present_skills else "None")

        st.write("### ❌ Skills Missing")
        st.write(", ".join(missing_skills) if missing_skills else "None")

# -------- BULK UPLOAD --------
st.subheader("🔹 Bulk CSV Upload")
uploaded_file = st.file_uploader("Upload Resume CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if 'Resume_str' not in df.columns:
        st.error("⚠️ CSV must have a column named 'Resume_str'.")
    else:
        predictions = []
        confidences = []
        scores = []
        skills_found = []
        skills_missing = []

        for resume in df['Resume_str']:
            cleaned = clean_text(resume)
            vector = vectorizer.transform([cleaned])

            pred = model.predict(vector)[0]
            predictions.append(pred)

            # Confidence
            try:
                prob = model.predict_proba(vector)
                conf = max(prob[0]) * 100
            except:
                conf = None

            confidences.append(conf)

            present, missing, match_score = highlight_skills(resume)

            scores.append(match_score)
            skills_found.append(", ".join(present))
            skills_missing.append(", ".join(missing))

        df['Predicted_Category'] = predictions
        df['Confidence (%)'] = confidences
        df['Skill Match (%)'] = scores
        df['Skills_Found'] = skills_found
        df['Skills_Missing'] = skills_missing

        st.success("✅ Bulk processing completed!")
        st.dataframe(df)