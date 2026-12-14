import pandas as pd
import joblib
model = joblib.load("models/random_forest.pkl")

scaler = joblib.load("models/scaler.pkl")

threshold = joblib.load("models/threshold.pkl")

print("Model loaded successfully!")
print("scaler loaded successfully!")
print("Threshold:", threshold)
df = pd.read_csv("data/creditcard.csv")
df = df.drop_duplicates()
X = df.drop("Class", axis=1)
y = df["Class"]

transaction = X[y == 1].iloc[[0]]

print("\nTransaction selected:")
print(transaction)

transaction_scaled = scaler.transform(transaction)
print("\nTransaction scaled successfully!")

probabilities = model.predict_proba(transaction_scaled)
fraud_probability = probabilities[0][1]

print("\nFraud Probability:", fraud_probability)
if fraud_probability >= threshold:
    prediction = "FRAUD"
else:
    prediction = "LEGITIMATE"

print("\nFinal Prediction:", prediction)

def predict_transaction(transaction):
    transaction_scaled = scaler.transform(transaction)
    probabilities = model.predict_proba(transaction_scaled)
    fraud_probability = probabilities[0][1]

    if fraud_probability >= threshold:
        prediction = "Fraud"
    else:
        prediction = "Legitimate"
    return fraud_probability, prediction