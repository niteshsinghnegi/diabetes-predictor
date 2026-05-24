from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import os

# reduce TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)

# load model + scaler
model = load_model("model.h5")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:
        # SAFE INPUT MAPPING (IMPORTANT)
        features = [
            float(request.form['f1']),
            float(request.form['f2']),
            float(request.form['f3']),
            float(request.form['f4']),
            float(request.form['f5']),
            float(request.form['f6']),
            float(request.form['f7']),
            float(request.form['f8'])
        ]

        # convert + scale
        input_data = np.array([features])
        input_data = scaler.transform(input_data)

        # prediction
        prediction = model.predict(input_data)[0][0]

        # RESULT LOGIC
        if prediction > 0.5:
            result = "High Risk of Diabetes"
            confidence = round(prediction * 100, 2)
        else:
            result = "Low Risk of Diabetes"
            confidence = round((1 - prediction) * 100, 2)

        # send extra info to UI (premium touch)
        return render_template(
            'index.html',
            prediction_text=result,
            confidence=confidence
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=False)