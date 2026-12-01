import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load model
model = joblib.load("Model/churn_model.pkl")

# Load dataset
data = pd.read_csv("customer_churn.csv/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Remove customerID
if "customerID" in data.columns:
    data = data.drop("customerID", axis=1)

# Convert TotalCharges to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data = data.dropna()

# Encode categorical columns
encoder = LabelEncoder()
for column in data.select_dtypes(include=["object","string"]).columns:
    data[column] = encoder.fit_transform(data[column].astype(str))

# Features
X = data.drop("Churn", axis=1)

# Predict first customer
prediction = model.predict(X.iloc[[0]])

if prediction[0] == 1:
    print("Customer will churn.")
else:
    print("Customer will stay.")