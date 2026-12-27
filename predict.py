import joblib
import re

# Load saved model
model = joblib.load("fake_news_model.pkl")

# Load saved TF-IDF vectorizer
tfidf = joblib.load("tfidf_vectorizer.pkl")

print("MODEL LOADED SUCCESSFULLY!")
# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
    # Get news input from user
news = input("\nEnter news text: ")

# Clean the news
cleaned_news = clean_text(news)

# Convert text into TF-IDF format
news_tfidf = tfidf.transform([cleaned_news])

# Predict news
prediction = model.predict(news_tfidf)

# Display result
if prediction[0] == 0:
    print("\nPrediction: Fake News")
else:
    print("\nPrediction: Real News")