import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df = df.copy()

    # Drop unnecessary columns
    if "EmployeeNumber" in df.columns:
        df.drop("EmployeeNumber", axis=1, inplace=True)

    # Encode categorical variables
    le = LabelEncoder()

    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])

    return df

if __name__ == "__main__":
    df = load_data("../data/hr_data.csv")
    df_clean = preprocess(df)
    print(df_clean.head())