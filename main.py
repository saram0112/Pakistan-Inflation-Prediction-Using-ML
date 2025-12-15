from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load(r"pakistan_inflation_data.model.pkl")
scaler = None  # Load scaler here if used: joblib.load("scaler.pkl")

# -----------------------
# Home page with styled form
# -----------------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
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
                a {
                    display: inline-block;
                    margin-top: 20px;
                    text-decoration: none;
                    color: #4CAF50;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Inflation Prediction Model</h2>
                <form action="/predict" method="post">
                    Oil Price USD/Barrel:<br>
                    <input type="number" step="any" name="oil_price" required><br>
                    
                    Exchange Rate PKR/USD:<br>
                    <input type="number" step="any" name="exchange_rate" required><br>
                    
                    Interest Rate (%):<br>
                    <input type="number" step="any" name="interest_rate" required><br>
                    
                    Money Supply M2 (Billion):<br>
                    <input type="number" step="any" name="money_supply" required><br>
                    
                    <button type="submit">Predict</button>
                </form>
            </div>
        </body>
    </html>
    """

# -----------------------
# Prediction route
# -----------------------
@app.post("/predict", response_class=HTMLResponse)
def predict(
    oil_price: float = Form(...),
    exchange_rate: float = Form(...),
    interest_rate: float = Form(...),
    money_supply: float = Form(...)
):
    input_data = np.array([[oil_price, exchange_rate, interest_rate, money_supply]])
    
    if scaler:
        input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)[0]
    prediction_text = f"Predicted Inflation YoY: {round(prediction, 2)}%"

    return f"""
    <html>
        <head>
            <title>Prediction Result</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f4f4f9;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    height: 100vh;
                }}
                .container {{
                    background-color: #fff;
                    padding: 30px 40px;
                    border-radius: 10px;
                    box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
                    width: 400px;
                    text-align: center;
                }}
                h2 {{
                    color: #333;
                }}
                a {{
                    display: inline-block;
                    margin-top: 20px;
                    text-decoration: none;
                    color: #4CAF50;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>{prediction_text}</h2>
                <a href="/">Go Back</a>
            </div>
        </body>
    </html>
    """
