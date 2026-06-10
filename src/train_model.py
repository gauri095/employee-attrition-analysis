import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "hr_data.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)

# Encode target
df["Attrition"] = df["Attrition"].map({
    "Yes": 1,
    "No": 0
})

# Remove EmployeeID if present
if "EmployeeID" in df.columns:
    df.drop("EmployeeID", axis=1, inplace=True)

# One-hot encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Features and target
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.2%}")

# Save model
joblib.dump(model, MODEL_DIR / "model.pkl")

# Save feature names (important for prediction)
joblib.dump(list(X.columns), MODEL_DIR / "feature_names.pkl")

print("model.pkl saved successfully.")