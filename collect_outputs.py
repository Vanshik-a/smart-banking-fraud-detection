"""Run: python collect_outputs.py
Prints every number needed for the report (uses the SAVED model, no retraining)."""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)

raw = pd.read_csv("data/creditcard.csv")
print("== DATASET ==")
print("Original shape        :", raw.shape)
print("Original fraud count  :", int(raw["Class"].sum()),
      f"({raw['Class'].mean()*100:.3f}%)")
df = raw.drop_duplicates()
print("Duplicates removed    :", len(raw) - len(df))
print("Shape after dedup     :", df.shape)
print("Legit / Fraud (dedup) :", int((df['Class'] == 0).sum()), "/", int(df['Class'].sum()))

X, y = df.drop("Class", axis=1), df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("\n== SPLIT ==")
print("Train:", X_train.shape, "fraud:", int(y_train.sum()))
print("Test :", X_test.shape, "fraud:", int(y_test.sum()))

model = joblib.load("models/random_forest.pkl")
scaler = joblib.load("models/scaler.pkl")
threshold = joblib.load("models/threshold.pkl")
probs = model.predict_proba(scaler.transform(X_test))[:, 1]

print("\n== RANDOM FOREST ON TEST SET ==")
print("ROC-AUC :", round(roc_auc_score(y_test, probs), 4))
print("PR-AUC  :", round(average_precision_score(y_test, probs), 4))
for t in [0.50, 0.40, 0.30, float(threshold), 0.10]:
    pred = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"\nThreshold {t:.2f}  (saved threshold = {threshold})")
    print(f"  TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  Precision={precision_score(y_test, pred):.4f}  "
          f"Recall={recall_score(y_test, pred):.4f}  F1={f1_score(y_test, pred):.4f}")
