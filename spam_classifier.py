import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load data
df = pd.read_csv('data/spam.csv', encoding='latin-1')

# Keep only useful columns and rename
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

df['cleaned'] = df['text'].apply(clean_text)

df['label_enc'] = df['label'].map({'ham': 0, 'spam':1})

X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label_enc'], test_size=0.2, random_state=42, stratify=df['label_enc']
)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

def predict(message):
    cleaned = clean_text(message)
    vec = tfidf.transform([cleaned])
    result = int(model.predict(vec)[0])
    prob = model.predict_proba(vec)[0]
    label = 'SPAM' if result == 1 else 'HAM'
    print(f"\nMessage : {message}")
    print(f"Result : {label} (spam probability: {prob[1]:.2%})")

predict("Congratulations! You've won a free iPhone. Click here to claim now!")
predict("Hey, are we still meeting for lunch tomorrow?")
predict("Your account has been compromised. Call us immediately to verify.")

with open('spam_model.pkl', 'wb')as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

print("\nModel and vectorizer saved")

