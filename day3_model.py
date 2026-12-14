import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix, classification_report
import shap

df = pd.read_csv("data/creditcard.csv")

df = df.drop_duplicates()

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

model.fit(X_train_scaled, y_train)
print("\nModel training complete!")


y_pred = model.predict(X_test_scaled)
print("\nPredictions completed!")

print("\nFirst 20 Predictions:")
print(y_pred[:20])


cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

from sklearn.metrics import confusion_matrix, classification_report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)
print("\nRandom Forest training completed!")

rf_pred = rf_model.predict(X_test_scaled)
print("\nRandom Forest predictions completed!")

print("\nRandom forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))

rf_probabilities = rf_model.predict_proba(X_test_scaled)[:, 1]

print("\nProbability array shape:")
print(rf_probabilities.shape)

print("\nFirst 10 Fraud Probabilities:")
print(rf_probabilities[:10])

highest_probabilities = sorted(
    rf_probabilities,
    reverse=True
)
print("\nTop 10 highest Fraud Probabilities:")
print(highest_probabilities[:10])

threshold = 0.30

rf_pred_threshold = (
    rf_probabilities >= threshold
).astype(int)

print("\nConfusion Matrix - Threshold 0.30:")
print(confusion_matrix(y_test, rf_pred_threshold))

print("\nClassification Report - Threshold 0.30:")
print(classification_report(y_test, rf_pred_threshold))

thresholds = [0.50, 0.40, 0.30, 0.20, 0.10]
print("\nThreshold comparison:")
for threshold in thresholds:
    predictions = (rf_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions
    ).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1 = (
        2*precision*recall/(precision + recall)
        if (precision + recall)  > 0
          else 0
    )

    print(
        f"Threshold: {threshold:.2f} |"
        f"Precision: {precision:.2f} |"
        f"Recall: {recall:.2f} |"
        f"F1: {f1:.2f} |"
        f"FP: {fp} | FN: {fn}"
    )
explainer = shap.TreeExplainer(rf_model)
print("\nShap Explainer Created!")

X_shap = X_test_scaled[:100]
shap_values = explainer.shap_values(X_shap)
print("\nSHAP values calculated for 100 transactions!")

shap_values_fraud = shap_values[:, :, 1]
print("\nSHAP values shape:")
print(shap_values_fraud.shape)
shap.summary_plot(
    shap_values_fraud,
    X_shap,
    feature_names=X.columns
)
import joblib
import os
os.makedirs("models", exist_ok=True)
joblib.dump(rf_model, "models/random_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(0.20, "models/threshold.pkl")

print("\nModel saved successfully!")
print("Scaler saved successfully!")
print("Fraud threshold saved: 0.20")