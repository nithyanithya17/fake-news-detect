import streamlit as st
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import time
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# NLTK Downloads

nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text Preprocessing Function

def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)


# Load Model and Vectorizer

model_path = os.path.join("models", "model_lr.pkl")
tfidf_path = os.path.join("models", "tfidf.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(tfidf_path, "rb") as f:
    vectorizer = pickle.load(f)

# Custom CSS for Attractive UI

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #a1c4fd, #c2e9fb);
    font-family: 'Segoe UI', sans-serif;
}
.header { text-align: center; font-size: 42px; font-weight: bold; color: #2C3E50; margin-bottom: 5px; text-shadow: 1px 1px 3px rgba(0,0,0,0.1);}
.subheader { text-align: center; font-size: 18px; color: #34495e; margin-bottom: 30px;}
.card { background-color: rgba(255, 255, 255, 0.95); border-radius: 14px; padding: 25px; box-shadow: 0 8px 25px rgba(0,0,0,0.1); margin-bottom: 20px; transition: transform 0.2s;}
.card:hover { transform: translateY(-3px); box-shadow: 0 12px 30px rgba(0,0,0,0.15);}
.sample-btn { padding: 10px 18px; border-radius: 8px; font-weight: bold; border: none; color: white; cursor: pointer; transition: transform 0.2s, box-shadow 0.2s;}
.sample-btn:hover { transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,0,0,0.2);}
.fake-btn { background-color: #e74c3c; }
.real-btn { background-color: #27ae60; }
.clear-btn { background-color: #95a5a6; }
.predict-btn { background-color: #34495e; color: white; padding: 14px; font-weight: bold; border-radius: 12px; font-size: 16px; width: 100%; transition: all 0.2s ease-in-out; border: none;}
.predict-btn:hover { background-color: #2c3e50; transform: scale(1.02); box-shadow: 0 6px 20px rgba(0,0,0,0.2);}
.result-fake { background-color: #fdecea; color: #c0392b; padding: 15px; border-radius: 12px; font-weight: bold; font-size: 20px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1);}
.result-real { background-color: #eafaf1; color: #1e8449; padding: 15px; border-radius: 12px; font-weight: bold; font-size: 20px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1);}
.conf-card { padding: 15px; border-radius: 12px; background-color: #d0e7ff; text-align: center; font-weight: bold; margin-bottom: 20px; color: #2c3e50; box-shadow: 0 4px 15px rgba(0,0,0,0.1);}
.footer { text-align: center; font-size: 14px; color: #2c3e50; margin-top: 40px;}
a { color: #2980b9; text-decoration: none; }
a:hover { text-decoration: underline; }
</style>
""", unsafe_allow_html=True)


# Sidebar with bullet model info

st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to:", ["🏠 Home", "💡 Tips", "ℹ️ About"])

st.sidebar.markdown("### 📊 Model Info")
st.sidebar.markdown("""
- **Algorithm:** Logistic Regression
- **Vectorizer:** TF-IDF
- **Training Dataset:** Labeled news articles
- **Prediction Output:** Fake (0) / Real (1)
- **Confidence Score:** 0% - 100%
""")

st.sidebar.markdown("### 👨‍💻 Developer")
st.sidebar.success("Created by: **Our Team**")

# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []


# Home Page

if page == "🏠 Home":
    st.markdown('<div class="header">🚨 Fake News Detection App</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader">Paste the news article below and click Predict to check if it is Fake or Real.</div>', unsafe_allow_html=True)

    # Sample Buttons Card
    st.markdown('<div class="card">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📰 Sample Fake"):
            st.session_state.news_text = "Breaking: Scientists confirm the moon is made of cheese!"
    with col2:
        if st.button("📰 Sample Real"):
            st.session_state.news_text = "Tugboat Nandimithra to be restored soon, Gotaimbara could be next"
    with col3:
        if st.button("🗑 Clear"):
            st.session_state.news_text = ""
    st.markdown('</div>', unsafe_allow_html=True)

    # Two-column layout: Input and Results
    col_input, col_result = st.columns([2, 1])
    with col_input:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        news_input = st.text_area("📝 News Text:", value=st.session_state.get("news_text",""), key="news_text", height=200)
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("🔍 Predict", key="predict_btn"):
            if news_input.strip() == "":
                st.warning("⚠️ Please enter some text to predict.")
            else:
                with st.spinner("Analyzing the news..."):
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i+1)

                    clean_input = clean_text(news_input)
                    vectorized_input = vectorizer.transform([clean_input])
                    prediction = model.predict(vectorized_input)[0]
                    confidence = model.predict_proba(vectorized_input).max() * 100

                st.session_state.history.append({"text": news_input, "prediction": prediction, "confidence": confidence})

    with col_result:
        if st.session_state.history:
            last = st.session_state.history[-1]
            conf_value = int(last["confidence"])
            # Display confidence only once
            st.markdown(f'<div class="conf-card">Model Confidence: {conf_value}%</div>', unsafe_allow_html=True)
            if last["prediction"] == 0:
                st.markdown('<div class="result-fake">🚫 This is fake news 😡</div>', unsafe_allow_html=True)
                st.snow()
            else:
                st.markdown('<div class="result-real">✅ This is Real News 😃</div>', unsafe_allow_html=True)
                st.balloons()

    # Show last 5 predictions without repeating confidence
    if st.session_state.history:
        st.markdown('<div class="card"><h4>📜 Last Predictions</h4></div>', unsafe_allow_html=True)
        for item in st.session_state.history[-5:][::-1]:
            pred_text = "✅ Real" if item["prediction"]==1 else "🚫 Fake"
            st.write(f"{pred_text} | News snippet: {item['text'][:80]}...")


# Tips Page
elif page == "💡 Tips":
    st.markdown('<div class="header">💡 Tips to Spot Fake News</div>', unsafe_allow_html=True)
    st.write("""
    1. **Check the Source** – Reliable outlets have credibility.
    2. **Look for Evidence** – References, quotes, or data.
    3. **Watch for Clickbait** – Sensational headlines mislead.
    4. **Verify Multiple Sources** – Cross-check facts.
    5. **Check the Date** – Old news can resurface as new.
    """)
    st.info("This tool is an aid, not a replacement for critical thinking.")


# About Page

elif page == "ℹ️ About":
    st.markdown('<div class="header">ℹ️ About This App</div>', unsafe_allow_html=True)
    st.write("""
    This Fake News Detection App uses a **Logistic Regression** model trained on labeled news datasets.
    It applies **TF-IDF** vectorization to transform text into numerical form for prediction.

    **Key Features:**
    - Real-time prediction
    - Confidence score
    - Professional clean UI
    - Prediction history
    """)
    st.success("Version: 2.0.0")


# Footer

st.markdown("""
<div class="footer">
    Made with ❤️ by Our Team | <a href="https://github.com/ourteam/fakenewsapp" target="_blank">GitHub Repo</a>
</div>
""", unsafe_allow_html=True)
