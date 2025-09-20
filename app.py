from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib  # use joblib instead of pickle

# Load trained ML model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Flask setup
app = Flask(__name__, template_folder='templates')
CORS(app)

@app.route('/')
def home():
    return render_template('MlFrontEnd.html')  # Make sure this file is inside /templates

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')

    if not text.strip():
        return jsonify({'prediction': 'Invalid Input'})

    # Transform input using vectorizer
    text_vector = vectorizer.transform([text])

    # Predict using ML model
    prediction = model.predict(text_vector)[0]

    # Convert numeric labels to words
    label = "Spam" if prediction == 1 else "Not Spam"

    return jsonify({'prediction': label})

if __name__ == '__main__':
    # Default Flask port is 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
