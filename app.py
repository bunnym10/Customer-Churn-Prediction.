import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("Model/churn_model.pkl")

st.set_page_config(page_title="Customer Churn Prediction")

st.title("📊 Customer Churn Prediction")

gender = st.selectbox("Gender", ["Male", "Female"])
tenure = st.number_input("Tenure", 0, 72, 12)
monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

if st.button("Predict"):

    if gender == "Male":
        gender = 1
    else:
        gender = 0

    input_data = pd.DataFrame({
        "gender":[gender],
        "tenure":[tenure],
        "MonthlyCharges":[monthly],
        "TotalCharges":[total]
    })

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("🔴 Customer will Churn")
    else:
        st.success("🟢 Customer will Stay")