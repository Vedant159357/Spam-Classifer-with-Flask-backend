# 📧 Spam Email Classifier

A machine learning web app that classifies messages as **Spam** or **Ham (Not Spam)** using Naive Bayes and TF-IDF vectorization, served via a Flask web interface.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-97%25-brightgreen)

---

## 🖥️ Demo

Type any message into the web interface and instantly get a prediction with spam probability score.

| Message | Result |
|---|---|
| "Congratulations! You've won a free iPhone. Click here to claim now!" | 🔴 SPAM (72.32%) |
| "Hey, are we still meeting for lunch tomorrow?" | 🟢 HAM (0.18%) |

---

## 📁 Project Structure

```
spam_classifier/
│
├── data/
│   └── spam.csv                  # SMS Spam Collection dataset
│
├── models/
│   ├── spam_model.pkl            # Trained Naive Bayes model
│   └── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
│
├── templates/
│   └── index.html                # Flask HTML template
│
├── spam_classifier.py            # Model training script
├── app.py                        # Flask web application
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

1. **Text Preprocessing** — Lowercasing, URL removal, punctuation stripping, stopword removal
2. **TF-IDF Vectorization** — Converts cleaned text into a 5000-feature numerical vector
3. **Multinomial Naive Bayes** — Trained on 4457 messages, predicts spam probability
4. **Flask Web App** — Accepts user input and returns prediction in the browser

---

## 📊 Model Performance

| Metric | Ham | Spam |
|---|---|---|
| Precision | 0.96 | 0.99 |
| Recall | 1.00 | 0.74 |
| F1 Score | 0.98 | 0.85 |
| **Accuracy** | | **97%** |

> Dataset is imbalanced (87% ham / 13% spam) — stratified split used to preserve ratio.

**Confusion Matrix:**
```
[[965   1]
 [ 38 111]]
```
Only 1 legitimate email misclassified as spam. 111 out of 149 spam correctly caught.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/spam-classifier.git
cd spam-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `spam.csv` from [Kaggle - SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it in the `data/` folder.

### 4. Train the model
```bash
python spam_classifier.py
```
This generates `spam_model.pkl` and `tfidf_vectorizer.pkl` inside the `models/` folder.

### 5. Run the web app
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## 🛠️ Tech Stack

- **Python 3.12**
- **Scikit-learn** — TF-IDF, Naive Bayes, train/test split, evaluation metrics
- **NLTK** — Stopword removal
- **Flask** — Web framework
- **Pandas** — Data loading and manipulation
- **Pickle** — Model serialization

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
nltk
flask
matplotlib
seaborn
```

---

## 📌 Dataset

[SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) — 5572 SMS messages labeled as ham or spam.

---

## 🙋 Author

**Vedant** — CS Student | ML Enthusiast  
Building toward an AI/ML engineering career, one project at a time.

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).