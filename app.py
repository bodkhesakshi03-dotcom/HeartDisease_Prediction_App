import streamlit as st
import pandas as pd
import joblib

# Load saved objects
model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("Heart Disease Prediction App")

# Create input fields for each feature
age = st.number_input("Age", 18, 100, 52)
restingbp = st.number_input("RestingBP", 80, 200, 125)
cholesterol = st.number_input("Cholesterol", 100, 400, 212)
fastingbs = st.selectbox("FastingBS (0 = No, 1 = Yes)", [0, 1])
maxhr = st.number_input("MaxHR", 60, 220, 168)
oldpeak = st.number_input("Oldpeak", -2.0, 6.0, 1.0)

sex_m = st.selectbox("Sex (Male=1, Female=0)", [0, 1])
cp_ata = st.selectbox("ChestPainType_ATA", [0, 1])
cp_nap = st.selectbox("ChestPainType_NAP", [0, 1])
cp_ta = st.selectbox("ChestPainType_TA", [0, 1])
restecg_normal = st.selectbox("RestingECG_Normal", [0, 1])
restecg_st = st.selectbox("RestingECG_ST", [0, 1])
exang_y = st.selectbox("ExerciseAngina_Y", [0, 1])
slope_flat = st.selectbox("ST_Slope_Flat", [0, 1])
slope_up = st.selectbox("ST_Slope_Up", [0, 1])

# Collect inputs
sample_values = [age, restingbp, cholesterol, fastingbs, maxhr, oldpeak,
                 sex_m, cp_ata, cp_nap, cp_ta, restecg_normal, restecg_st,
                 exang_y, slope_flat, slope_up]

sample = pd.DataFrame([sample_values], columns=columns)
sample_scaled = scaler.transform(sample)

# Predict button
if st.button("Predict"):
    prediction = model.predict(sample_scaled)
    result = "Heart Disease" if prediction[0] == 1 else "No Heart Disease"
    st.success(f"Prediction: {result}")
