import pickle
import numpy as np
import streamlit as st

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")
st.title("Diabetes Prediction (KNN Model)")
st.write("Enter patient details below to predict diabetes risk.")


# Load the saved pipeline
@st.cache_resource
def load_model():
  with open("KNNmodel.pkl", "rb") as file:
    return pickle.load(file)


model = load_model()

# Input fields matching the 8 columns of diabetes.csv
col1, col2 = st.columns(2)

with col1:
  pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
  glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
  blood_pressure = st.number_input(
      "Blood Pressure", min_value=0, max_value=200, value=70
  )
  skin_thickness = st.number_input(
      "Skin Thickness", min_value=0, max_value=100, value=20
  )

with col2:
  insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
  bmi = st.number_input(
      "BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f"
  )
  dpf = st.number_input(
      "Diabetes Pedigree Function",
      min_value=0.0,
      max_value=3.0,
      value=0.5,
      format="%.3f",
  )
  age = st.number_input("Age", min_value=1, max_value=120, value=30)

# Predict button
if st.button("Predict"):
  input_data = np.array([[
      pregnancies,
      glucose,
      blood_pressure,
      skin_thickness,
      insulin,
      bmi,
      dpf,
      age,
  ]])
  prediction = model.predict(input_data)[0]
  probability = model.predict_proba(input_data)[0]

  if prediction == 1:
    st.error(
        f"**High Risk (Outcome: 1)** — Confidence: {probability[1]*100:.1f}%"
    )
  else:
    st.success(
        f"**Low Risk (Outcome: 0)** — Confidence: {probability[0]*100:.1f}%"
    )
