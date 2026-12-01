import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("customer_churn.csv/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Keep only required columns
data = data[["gender","tenure","MonthlyCharges","TotalCharges","Churn"]]

# Convert TotalCharges
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data = data.dropna()

# Encode
le = LabelEncoder()
data["gender"] = le.fit_transform(data["gender"])
data["Churn"] = le.fit_transform(data["Churn"])

# Features
X = data[["gender","tenure","MonthlyCharges","TotalCharges"]]
y = data["Churn"]

# Train
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "Model/churn_model.pkl")

print("Model trained successfully!")