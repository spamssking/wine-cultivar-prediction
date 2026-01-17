from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "wine_cultivar_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 6 input features
        alcohol = float(request.form["alcohol"])
        malic_acid = float(request.form["malic_acid"])
        ash = float(request.form["ash"])
        flavanoids = float(request.form["flavanoids"])
        color_intensity = float(request.form["color_intensity"])
        proline = float(request.form["proline"])

        features = [[alcohol, malic_acid, ash, flavanoids, color_intensity, proline]]
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Wine Cultivar: {prediction[0]}"
        )

    except:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter valid numeric values."
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
