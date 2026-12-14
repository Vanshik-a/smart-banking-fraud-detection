"""Run once on YOUR machine (needs data/creditcard.csv) to create demo inputs.
Picks one fraud and one legitimate row from the TEST split (unseen by the model)."""
import json
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/creditcard.csv").drop_duplicates()
X, y = df.drop("Class", axis=1), df["Class"]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

fraud = X_test[y_test == 1].iloc[0].to_dict()
legit = X_test[y_test == 0].iloc[0].to_dict()
json.dump(fraud, open("sample_fraud.json", "w"), indent=2)
json.dump(legit, open("sample_legit.json", "w"), indent=2)
X_test.sample(50, random_state=1).to_csv("sample_upload.csv", index=False)
print("Created sample_fraud.json, sample_legit.json, sample_upload.csv")
