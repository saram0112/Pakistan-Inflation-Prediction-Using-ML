from flask import Flask, render_template_string, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load(r'pakistan_inflation_data.model.pkl')

# List of features
features = ['Oil Price USD/Barrel', 'Exchange Rate PKR/USD', 'Interest Rate (%)', 'Money Supply M2 (Billion)']

# HTML template as a string
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Inflation Prediction</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background-color: #f4f4f9;
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
        }
        .container {
            background-color: #fff;
            padding: 30px 40px;
            border-radius: 10px;
            box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
            width: 400px;
            text-align: center;
        }
        input[type=number] {
            width: 90%;
            padding: 8px;
            margin: 8px 0;
            border-radius: 5px;
            border: 1px solid #ccc;
        }
        button {
            background-color: #4CAF50;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
        }
        button:hover {
            background-color: #45a049;
        }
        h2 {
            color: #333;
        }
        .prediction {
            margin-top: 20px;
            font-size: 18px;
            color: #4CAF50;
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>Inflation Prediction Model</h2>
        <form method="POST">
            {% for feature in features %}
                {{ feature }}:<br>
                <input type="number" step="any" name="{{ feature }}" required><br>
            {% endfor %}
            <button type="submit">Predict</button>
        </form>
        {% if prediction %}
            <div class="prediction">
                <strong>{{ prediction }}</strong>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

# Flask route
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        # Collect input values
        values = [float(request.form[feature]) for feature in features]
        final_input = np.array(values).reshape(1, -1)

        # Predict inflation
        result = model.predict(final_input)[0]
        prediction = f"Predicted Inflation YoY: {round(result, 2)}%"

    return render_template_string(HTML_TEMPLATE, features=features, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse