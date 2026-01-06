import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load model artifacts
model = pickle.load(open("adherence_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# Load encoders
med_enc = pickle.load(open("Medicine_Name_encoder.pkl", "rb"))
cond_enc = pickle.load(open("Condition_encoder.pkl", "rb"))
gender_enc = pickle.load(open("Gender_encoder.pkl", "rb"))

# UI
st.title("🩺 Medicine Truth Label AI")

age = st.number_input("Age", 18, 100)
gender = st.selectbox("Gender", ["Male", "Female"])
condition = st.text_input("Condition")
medicine = st.text_input("Medicine Name")

if st.button("Analyze"):

    try:
        # Encode inputs
        input_row = {
            "Medicine_Name": med_enc.transform([medicine])[0],
            "Condition": cond_enc.transform([condition])[0],
            "Age": age,
            "Gender": gender_enc.transform([gender])[0],
            "Side_Effect_Severity": 3,
            "Price_INR": 200,
            "Dosage_mg": 500,
            "Effectiveness_Score": 7,
            "Chronic_Use": 0
        }

        df_input = pd.DataFrame([input_row])[features]
        scaled = scaler.transform(df_input)

        pred = model.predict(scaled)[0]

        if pred == 1:
            st.success("Low adherence risk")
        else:
            st.warning("High adherence risk")

    except Exception as e:
        st.error(f"Input error: {e}")

st.warning(
    "⚠ Educational use only. Always consult a doctor."
)
