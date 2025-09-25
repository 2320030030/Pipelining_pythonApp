from flask import Flask, request, render_template
import numpy as np
import os
from tensorflow.keras.models import load_model
from model import train_model

app = Flask(__name__)
MODEL_PATH = "trained_model.h5"

# Load or train model
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
else:
    model = train_model()

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        try:
            num1 = float(request.form["num1"])
            num2 = float(request.form["num2"])
            input_data = np.array([[num1, num2]])
            prediction = model.predict(input_data, verbose=0)
            result = f"Predicted Sum: {prediction[0][0]:.2f}"
        except Exception:
            result = "⚠️ Please enter valid numbers."
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
