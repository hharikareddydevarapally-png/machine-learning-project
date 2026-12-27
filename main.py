import pandas as pd
import re 
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import json 

# Load Fake News Dataset
df_fake = pd.read_csv("dataset/Fake.csv")

# Load Real News Dataset
df_true = pd.read_csv("dataset/True.csv")
fake_count = len(df_fake)
real_count = len(df_true)

print("Fake News Count:", fake_count)
print("Real News Count:", real_count)
labels = ["Fake News", "Real News"]
values = [fake_count, real_count]

plt.figure(figsize=(7, 5))

plt.bar(labels, values, color=["red", "green"])

plt.title("Fake vs Real News Distribution")
plt.xlabel("News Category")
plt.ylabel("Number of Records")

plt.show()

# Display first 5 records
print("FAKE NEWS DATASET")
print(df_fake.head())

print("\nREAL NEWS DATASET")
print(df_true.head())
print("\nFAKE DATASET SHAPE:")
print(df_fake.shape)

print("\nREAL DATASET SHAPE:")
print(df_true.shape)

print("\nFAKE DATASET COLUMNS:")
print(df_fake.columns)

print("\nREAL DATASET COLUMNS:")
print(df_true.columns)
# Add labels to datasets
df_fake["class"] = 0
df_true["class"] = 1
print("\nFAKE NEWS LABELS:")
print(df_fake["class"].value_counts())

print("\nREAL NEWS LABELS:")
print(df_true["class"].value_counts())
# Combine both datasets
df = pd.concat([df_fake, df_true], axis=0)

# Check combined dataset
print("\nCOMBINED DATASET:")
print(df.head())

print("\nCOMBINED DATASET SHAPE:")
print(df.shape)
print("\nCLASS DISTRIBUTION:")
print(df["class"].value_counts())
# Shuffle the dataset
df = df.sample(frac=1, random_state=42)

# Reset index
df = df.reset_index(drop=True)

# Display shuffled dataset
print("\nSHUFFLED DATASET:")
print(df.head(10))
# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())
# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())
# Remove duplicate records
df = df.drop_duplicates()

# Check duplicates again
print("\nDUPLICATES AFTER CLEANING:")
print(df.duplicated().sum())

# Check updated dataset size
print("\nUPDATED DATASET SHAPE:")
print(df.shape)
# Select important columns
df = df[["title", "text", "class"]]

# Display selected columns
print("\nSELECTED COLUMNS:")
print(df.columns)

print("\nUPDATED DATASET:")
print(df.head())
# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
# Apply text cleaning
df["text"] = df["text"].apply(clean_text)
df["title"] = df["title"].apply(clean_text)

# Display cleaned text
print("\nCLEANED NEWS:")
print(df[["title", "text"]].head())    
# Combine title and text
df["content"] = df["title"] + " " + df["text"]

# Prepare features and labels
X = df["content"]
y = df["class"]

# Display features and labels
print("\nFEATURES:")
print(X.head())

print("\nLABELS:")
print(y.head())
# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Display dataset sizes
print("\nTRAINING DATA SIZE:", len(X_train))
print("TESTING DATA SIZE:", len(X_test))
# Convert text into numerical features using TF-IDF
tfidf = TfidfVectorizer(max_features=5000)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Display TF-IDF shapes
print("\nTF-IDF TRAINING DATA SHAPE:")
print(X_train_tfidf.shape)

print("\nTF-IDF TESTING DATA SHAPE:")
print(X_test_tfidf.shape)
# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train_tfidf, y_train)

print("\nMODEL TRAINING COMPLETED!")
# Save trained model and TF-IDF vectorizer
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")
# Predict using testing data
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")

# Classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))
report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)
metrics = {
    "Accuracy": accuracy * 100,
    "Precision": report["weighted avg"]["precision"] * 100,
    "Recall": report["weighted avg"]["recall"] * 100,
    "F1 Score": report["weighted avg"]["f1-score"] * 100
}

with open("performance_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Performance Metrics Saved Successfully!")

print("Precision:", report["weighted avg"]["precision"] * 100)
print("Recall:", report["weighted avg"]["recall"] * 100)
print("F1 Score:", report["weighted avg"]["f1-score"] * 100)
# Confusion matrix
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Fake", "Real"])
plt.yticks([0, 1], ["Fake", "Real"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center")

plt.colorbar()
plt.show()
# Custom News Prediction
news = input("\nEnter news text: ")

# Clean the input news
cleaned_news = clean_text(news)

# Convert text into TF-IDF format
news_tfidf = tfidf.transform([cleaned_news])

# Predict the news
prediction = model.predict(news_tfidf)

# Display result
if prediction[0] == 0:
    print("Prediction: Fake News")
else:
    print("Prediction: Real News")