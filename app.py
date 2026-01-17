import gradio as gr
import pandas as pd
import pickle
import numpy as np

# Load Trained Model
with open("diabetes_logistic_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# Prediction Function
def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree,
    age
):
    # Create DataFrame
    input_df = pd.DataFrame([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    # Prediction
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        return "Prediction: Diabetic"
    else:
        return "Prediction: Not Diabetic"

# Gradio Interface
inputs = [
    gr.Number(label="Pregnancies"),
    gr.Number(label="Glucose Level"),
    gr.Number(label="Blood Pressure"),
    gr.Number(label="Skin Thickness"),
    gr.Number(label="Insulin"),
    gr.Number(label="BMI"),
    gr.Number(label="Diabetes Pedigree Function"),
    gr.Number(label="Age")
]

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs="text",
    title="Diabetes Prediction System",
    description="Enter patient medical details to predict diabetes status."
)

app.launch()