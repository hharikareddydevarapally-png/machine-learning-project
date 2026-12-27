import streamlit as st
import joblib
import re
import pandas as pd
import json
import matplotlib.pyplot as plt

# Load model and vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
with open("performance_metrics.json", "r") as f:
    metrics = json.load(f)
# Sidebar
st.sidebar.title("📰 Fake News Detector")

st.sidebar.write("AI-Based News Classification")

st.sidebar.divider()

st.sidebar.subheader("About Project")

st.sidebar.write(
    "This project uses Machine Learning "
    "to classify news articles as Fake or Real."
)

st.sidebar.divider()

st.sidebar.subheader("Technologies Used")

st.sidebar.write("""
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Matplotlib
""")    
st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Feature Extraction: TF-IDF")
st.sidebar.write("Dataset: Fake and Real News Dataset")
st.sidebar.write("Train-Test Split: 80% - 20%")
st.sidebar.divider()

st.sidebar.subheader("Disclaimer")

st.sidebar.info(
    "This system uses Machine Learning to identify "
    "patterns in news articles. Predictions may not "
    "always be accurate. Please verify news using "
    "reliable sources."
)
# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard title
st.title("Fake News Detection System")
st.write("AI-Based Fake and Real News Prediction")
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{metrics['Accuracy']:.2f}%")
col2.metric("Precision", f"{metrics['Precision']:.2f}%")

col3, col4 = st.columns(2)

col3.metric("Recall", f"{metrics['Recall']:.2f}%")
col4.metric("F1 Score", f"{metrics['F1 Score']:.2f}%")
st.subheader("Performance Metrics Visualization")

metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]

metric_values = [
    metrics["Accuracy"],
    metrics["Precision"],
    metrics["Recall"],
    metrics["F1 Score"]
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(metric_names, metric_values)

ax.set_title(
    "Model Performance Comparison",
    fontsize=16,
    fontweight="bold",
    pad=30
)
ax.set_xlabel("Performance Metrics")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)

for bar in bars:
    height = bar.get_height()
    ax.text(
    bar.get_x() + bar.get_width() / 2,
    height + 1,
    f"{height:.2f}%",
    ha="center",
    va="bottom",
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)



# News input
st.subheader("Enter News for Prediction")

news = st.text_area(
    "Paste your news article here:",
    height=200
)

# Prediction button
if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter news text.")

    else:
        # Clean text
        cleaned_news = re.sub(
            r'[^a-zA-Z\s]', '', news.lower()
        )
        cleaned_news = re.sub(
            r'\s+', ' ', cleaned_news
        ).strip()

        # Convert text into TF-IDF
        news_tfidf = tfidf.transform([cleaned_news])

        # Predict news
        prediction = model.predict(news_tfidf)

        # Calculate probabilities
        probability = model.predict_proba(news_tfidf)

        fake_probability = probability[0][0] * 100
        real_probability = probability[0][1] * 100

        confidence = max(probability[0]) * 100

        # Display prediction
        if prediction[0] == 0:
            result = "Fake News"
            st.error("Prediction: Fake News")
        else:
            result = "Real News"
            st.success("Prediction: Real News")

        # Display confidence
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # Display probabilities
        st.subheader("Prediction Probabilities")

        st.write(
            f"Fake News: {fake_probability:.2f}%"
        )
        st.progress(fake_probability / 100)

        st.write(
            f"Real News: {real_probability:.2f}%"
        )
        st.progress(real_probability / 100)

        # Save prediction in history
        st.session_state.history.append({
            "News": news,
            "Prediction": result,
            "Confidence": f"{confidence:.2f}%"
        })

# Prediction History - Outside button block
st.subheader("Prediction History")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No prediction history available.")
    