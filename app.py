from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        # Get user inputs
        alcohol = float(request.form["alcohol"])
        malic_acid = float(request.form["malic_acid"])
        alcalinity_of_ash = float(request.form["alcalinity_of_ash"])
        magnesium = float(request.form["magnesium"])
        flavanoids = float(request.form["flavanoids"])
        color_intensity = float(request.form["color_intensity"])

        # Prepare input for model
        input_data = np.array([[alcohol, malic_acid, alcalinity_of_ash,
                                magnesium, flavanoids, color_intensity]])

        input_scaled = scaler.transform(input_data)
        result = model.predict(input_scaled)[0]

        prediction = f"Cultivar {result + 1}"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
