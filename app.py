

import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/loan_prediction_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details to predict loan approval.")

# Input fields

applicant_name = st.text_input("Applicant Name")
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input(
    "Applicant Income", min_value=0, value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income", min_value=0, value=0
)

loan_amount = st.number_input(
    "Loan Amount", min_value=1, value=150
)

loan_term = st.selectbox(
    "Loan Amount Term (Months)", [360, 180, 120, 60, 36, 12]
)

credit_history = st.selectbox(
    "Credit History", [1.0, 0.0]
)

property_area = st.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

# Prediction button
if st.button("Predict Loan Status"):

    if not applicant_name.strip():
        st.warning("Please enter Applicant Name.")
    else:
        st.write("Applicant Name:", applicant_name)

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("Loan Approved! ✅")
    else:
        st.error("Loan Not Approved. ❌")

st.caption("Educational project only. Predictions are not actual lending decisions.")
