from flask import Flask, render_template, request, jsonify
import joblib
import os

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = "spam_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

model = None
vectorizer = None

def load_resources():
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return True
    return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        if not load_resources():
            return jsonify({'error': 'Model not trained yet'}), 500
    
    data = request.get_json()
    message = data.get('message', '')
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    # Vectorize and Predict
    tfidf_message = vectorizer.transform([message])
    prediction = model.predict(tfidf_message)[0]
    probability = model.predict_proba(tfidf_message)[0]
    
    label = "Spam" if prediction == 1 else "Ham (Not Spam)"
    confidence = float(max(probability)) * 100
    
    return jsonify({
        'prediction': label,
        'confidence': f"{confidence:.2f}%",
        'is_spam': bool(prediction == 1)
    })

if __name__ == '__main__':
    load_resources()
    app.run(debug=True, port=5000)
