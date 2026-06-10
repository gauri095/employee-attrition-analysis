# Employee Attrition Analysis

## Project Overview

Employee Attrition Analysis is a Data Analytics and Machine Learning project that helps organizations understand employee turnover and identify factors contributing to employee resignations.

The project performs:

* Exploratory Data Analysis (EDA)
* Employee attrition prediction using Machine Learning
* HR KPI dashboard using Streamlit
* Employee retention insights

---

## Objectives

* Analyze employee attrition patterns.
* Identify factors influencing resignations.
* Build a classification model to predict attrition.
* Create an interactive HR dashboard.

---

## Dataset Features

The dataset contains employee information such as:

* EmployeeID
* Age
* Gender
* Department
* JobRole
* MonthlyIncome
* YearsAtCompany
* OverTime
* JobSatisfaction
* WorkLifeBalance
* Attrition

Target Variable:

* Attrition (Yes / No)

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn
* Streamlit
* Joblib

---

## Project Structure

employee-attrition-analysis/

├── data/

│ └── hr_data.csv

├── dashboard/

│ └── app.py

├── src/

│ ├── preprocess.py

│ ├── train_model.py

│ └── predict.py

├── models/

│ ├── model.pkl

│ └── feature_names.pkl

├── requirements.txt

└── README.md

---

## Installation

### Clone Repository

git clone https://github.com/gauri095/employee-attrition-analysis.git

cd employee-attrition-analysis

### Create Virtual Environment

python -m venv .venv

### Activate Virtual Environment

Windows:

.venv\Scripts\activate

Linux/Mac:

source .venv/bin/activate

### Install Dependencies

pip install -r requirements.txt

---

## Training the Model

Run:

python src/train_model.py

Output:

* model.pkl
* feature_names.pkl

These files will be stored in the models folder.

---

## Running the Dashboard

Run:

python -m streamlit run dashboard/app.py

The dashboard will open in your browser.

---

## Dashboard Features

### KPIs

* Total Employees
* Attrition Rate

### Data Preview

* Uploaded HR dataset

### Machine Learning Predictions

* Employee Attrition Prediction
* Will Stay
* Will Leave

---

## Machine Learning Model

Algorithm:

* Random Forest Classifier

Evaluation Metrics:

* Accuracy Score
* Classification Report
* Confusion Matrix

---

## Future Enhancements

* SHAP Explainability
* Employee Risk Score
* Power BI Dashboard
* Flask/FastAPI Deployment
* Real-time Employee Retention Recommendations

---

## Author

Developed as part of a Data Analytics and Machine Learning project.
