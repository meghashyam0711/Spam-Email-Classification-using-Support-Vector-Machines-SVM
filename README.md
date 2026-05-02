# Email Guardian: Spam Classification using SVM

A high-performance, modern web application that utilizes **Support Vector Machines (SVM)** to accurately classify emails and messages as Spam or Ham (Legitimate).

![Spam Classification](https://img.shields.io/badge/Model-SVM-blueviolet?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.0+-black?style=for-the-badge&logo=flask)
![Accuracy](https://img.shields.io/badge/Accuracy-97.94%25-success?style=for-the-badge)

## Overview
This project demonstrates the power of Machine Learning in cybersecurity. By leveraging **TF-IDF (Term Frequency-Inverse Document Frequency)** for feature extraction and a **Linear Support Vector Machine** for classification, the system can distinguish between spam and legitimate content with over 97% accuracy.

## Key Features
- **SVM Core**: Robust classification using Scikit-Learn's SVM implementation.
- **Modern UI**: A premium "Glassmorphism" dashboard built with HTML5 and Vanilla CSS.
- **Real-time Prediction**: Instant analysis of text input with confidence scoring.
- **Automated Pipeline**: Includes a full training script that downloads the dataset and optimizes the model.

##  Tech Stack
- **Backend**: Flask (Python)
- **Machine Learning**: Scikit-Learn, Pandas, NumPy
- **Frontend**: HTML5, CSS3 (Glassmorphism), JavaScript (Fetch API)
- **Model Storage**: Joblib

##  Project Structure
```text
SVM/
├── data/               # Raw dataset storage
├── static/
│   └── style.css       # Premium styling
├── templates/
│   └── index.html      # Main dashboard interface
├── app.py              # Flask server & inference logic
├── train.py            # Model training & preprocessing
├── requirements.txt    # Project dependencies
├── spam_model.pkl      # Trained SVM model
└── vectorizer.pkl      # TF-IDF vectorizer
```

##  Setup & Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd SVM
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model (Optional)
The project comes with a pre-trained model. If you want to retrain it:
```bash
python train.py
```

### 4. Run the Application
```bash
python app.py
```
Visit `http://127.0.0.1:5000` in your browser.

## Model Performance
The model was trained on the UCI SMS Spam Collection dataset.
- **Accuracy**: 97.94%
- **Precision (Spam)**: 0.97
- **Recall (Spam)**: 0.87
- **F1-Score**: 0.92

##  UI Design
The interface features a **Dark Mode Glassmorphism** design, focusing on:
- Vibrant Indigo & Purple gradients.
- Backdrop blur effects.
- Smooth CSS transitions and micro-animations.
- Responsive layout for all screen sizes.

---
*Created as part of Project 5 - SEM 3 Mini Project.*
