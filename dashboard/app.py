import streamlit as st
import pandas as pd
import joblib
import os

# model = joblib.load("../models/model.pkl")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "..", "models", "model.pkl")

model = joblib.load(model_path)

st.title("📊 Employee Attrition Dashboard")

uploaded_file = st.file_uploader("Upload HR Data", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write(df.head())

    st.subheader("KPIs")

    st.metric("Total Employees", len(df))
    st.metric("Attrition Rate", f"{(df['Attrition'].value_counts(normalize=True).get('Yes', 0)*100):.2f}%")

    st.subheader("Predictions")

prediction_df = df.copy()

if "Attrition" in prediction_df.columns:
    prediction_df = prediction_df.drop("Attrition", axis=1)

prediction_df = pd.get_dummies(prediction_df, drop_first=True)

features = joblib.load(
    os.path.join(BASE_DIR, "..", "models", "feature_names.pkl")
)

prediction_df = prediction_df.reindex(
    columns=features,
    fill_value=0
)

preds = model.predict(prediction_df)

df["Prediction"] = preds

st.write(df)