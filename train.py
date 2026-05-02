import pandas as pd
import numpy as np
import requests
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# Configuration
DATA_URL = "https://raw.githubusercontent.com/mohitgupta-1O1/Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "spam.csv")
MODEL_PATH = "spam_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

def download_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    if not os.path.exists(DATA_PATH):
        print(f"Downloading dataset from {DATA_URL}...")
        response = requests.get(DATA_URL)
        with open(DATA_PATH, 'wb') as f:
            f.write(response.content)
        print("Download complete.")

def train_model():
    # Load dataset
    print("Loading data...")
    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    
    # Preprocessing
    # The dataset has extra unnamed columns, we only need v1 (label) and v2 (text)
    df = df[['v1', 'v2']]
    df.columns = ['label', 'text']
    
    # Encode labels: spam -> 1, ham -> 0
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)
    
    # Feature Extraction
    print("Vectorizing text data...")
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train SVM Model
    print("Training SVM model...")
    # Using Linear kernel as it's generally good for text classification
    model = SVC(kernel='linear', C=1.0, probability=True)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluation
    predictions = model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    # Save Model and Vectorizer
    print("Saving model and vectorizer...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("Model saved successfully.")

if __name__ == "__main__":
    download_data()
    train_model()
