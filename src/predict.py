import joblib
import pandas as pd

model = joblib.load("../models/model.pkl")

def predict_employee(data):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return "Will Leave" if prediction[0] == 1 else "Will Stay"