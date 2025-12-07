import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample training dataset (you can expand this later)
texts = [
    "I am very happy today",
    "This is a joyful moment",
    "I feel calm and relaxed",
    "I am peaceful right now",
    "I am feeling sad",
    "I am tired and low",
    "I am stressed about exams",
    "I feel anxious",
    "I am very energetic and active",
    "I am angry and frustrated",
]

labels = [
    "happy",
    "happy",
    "calm",
    "calm",
    "sad",
    "sad",
    "stressed",
    "stressed",
    "energetic",
    "angry",
]

# Convert text → numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Train the model
model = MultinomialNB()
model.fit(X, labels)

# Save model
joblib.dump(model, "emotion_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model training complete! Files saved:")
print("emotion_model.pkl")
print("vectorizer.pkl")
