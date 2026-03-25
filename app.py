from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Load dataset
df = pd.read_csv("Twitter_Data.csv")

# Use clean_text column
df.dropna(subset=['clean_text', 'category'], inplace=True)

X = df['clean_text']
y = df['category']

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X_vec = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vec, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['tweet'].lower()

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    if pred == 1:
        result = "Positive 😊"
    elif pred == 0:
        result = "Neutral 😐"
    else:
        result = "Negative 😡"

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)