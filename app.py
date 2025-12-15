import streamlit as st
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load model (replace scaler if used)
model = joblib.load(r"pakistan_inflation_data.model.pkl")
# scaler = joblib.load(r"pakistan_inflation_scaler.pkl")  # Uncomment if scaling was used
scaler = None  # Set to None if no scaler

st.title("Inflation Prediction Model")
st.write("Enter macroeconomic indicators to predict Inflation YoY in Pakistan")

# Input fields
oil_price = st.number_input("Oil Price USD/Barrel")
exchange_rate = st.number_input("Exchange Rate PKR/USD")
interest_rate = st.number_input("Interest Rate (%)")
money_supply = st.number_input("Money Supply M2 (Billion)")

if st.button("Predict"):
    input_data = np.array([[oil_price, exchange_rate, interest_rate, money_supply]])
    
    if scaler:
        input_data = scaler.transform(input_data)
    
    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Inflation YoY: {round(prediction, 2)}%")