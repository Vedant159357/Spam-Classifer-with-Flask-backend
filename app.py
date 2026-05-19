
from flask import Flask, render_template, request
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet = True)
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

#load saved model and vectorizer
with open('models/spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'https\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    probability = None
    message = None

    if request.method == 'POST':
        message = request.form['message']
        cleaned = clean_text(message)
        vec = tfidf.transform([cleaned])
        pred = int(model.predict(vec)[0])
        prob = model.predict_proba(vec)[0]
        result = 'SPAM' if pred == 1 else 'HAM'
        probability = f"{prob[1]:.2%}"

    return render_template('index.html', result=result, probability=probability, message=message)

if __name__ == '__main__':
    app.run(debug=True)