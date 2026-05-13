import streamlit as st
import joblib
import numpy as np

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ================= LOAD MODEL =================
model = joblib.load("heart_disease_model.pkl")

# ================= TITLE =================
st.title("❤️ Heart Disease Prediction")

st.write("""
Enter the patient's basic health information below
to check the possible risk of heart disease.
""")

st.divider()

# ================= USER INPUTS =================
st.subheader("Patient Information")

# Age
age = st.slider(
    "Age",
    1,
    100,
    45
)

# Gender
gender = st.radio(
    "Gender",
    ["Male", "Female"]
)

sex = 1 if gender == "Male" else 0

# Chest Pain
chest_pain = st.selectbox(
    "Chest Pain Experience",
    [
        "No Chest Pain",
        "Mild Chest Pain",
        "Moderate Chest Pain",
        "Severe Chest Pain"
    ]
)

cp_mapping = {
    "No Chest Pain": 0,
    "Mild Chest Pain": 1,
    "Moderate Chest Pain": 2,
    "Severe Chest Pain": 3
}

cp = cp_mapping[chest_pain]

# Blood Pressure
trestbps = st.number_input(
    "Blood Pressure",
    min_value=80,
    max_value=250,
    value=120,
    help="Normal blood pressure is around 120 mm Hg."
)

# Cholesterol
chol = st.number_input(
    "Cholesterol Level",
    min_value=100,
    max_value=600,
    value=200,
    help="Normal cholesterol is usually below 200 mg/dL."
)

# Heart Rate
thalach = st.slider(
    "Maximum Heart Rate",
    60,
    220,
    150
)

st.divider()

# ================= HIDDEN DEFAULT VALUES =================
# These are automatically filled for the model

fbs = 0
restecg = 1
exang = 0
oldpeak = 1.0
slope = 1
ca = 0
thal = 2

# ================= PREDICTION =================
if st.button("Check Heart Disease Risk"):

    input_data = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Possible Risk of Heart Disease Detected")

        st.write(
            f"Estimated Risk Level: {probability[1] * 100:.2f}%"
        )

    else:
        st.success("Low Risk of Heart Disease")

        st.write(
            f"Estimated Safety Level: {probability[0] * 100:.2f}%"
        )

    st.info("""
    Note: This AI prediction is for educational purposes only
    and should not replace professional medical advice.
    """)