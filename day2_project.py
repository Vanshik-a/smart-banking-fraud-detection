# ============================================================
# SMART BANKING FRAUD DETECTION
# DAY 2 - DATA LOADING, ANALYSIS AND PREPROCESSING
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT PANDAS
# ------------------------------------------------------------

# Pandas is used to load, manipulate and analyze our dataset.
import pandas as pd


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

# Read the credit card transaction dataset from the data folder.
df = pd.read_csv("data/creditcard.csv")


# ------------------------------------------------------------
# 3. VIEW THE DATASET
# ------------------------------------------------------------

# Display the first 5 rows of the dataset.
print(df.head())

# Display the number of rows and columns.
print("\nDataset Shape:")
print(df.shape)

# Display all column names.
print("\nColumns:")
print(df.columns)


# ------------------------------------------------------------
# 4. UNDERSTAND THE DATASET
# ------------------------------------------------------------

# Display information about:
# - Number of rows
# - Number of non-null values
# - Data types of each column
print("\nDataset Information:")
df.info()


# ------------------------------------------------------------
# 5. CHECK FOR MISSING VALUES
# ------------------------------------------------------------

# Check how many missing values exist in each column.
# If the result is 0, that column has no missing values.
print("\nMissing Values:")
print(df.isnull().sum())


# ------------------------------------------------------------
# 6. CHECK FOR DUPLICATE TRANSACTIONS
# ------------------------------------------------------------

# Count the number of rows that are exact duplicates.
print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ------------------------------------------------------------
# 7. CHECK FRAUD VS LEGITIMATE TRANSACTIONS
# ------------------------------------------------------------

# Class column is our target:
# 0 = Legitimate transaction
# 1 = Fraudulent transaction
print("\nClass Distribution:")
print(df["Class"].value_counts())


# ------------------------------------------------------------
# 8. REMOVE DUPLICATE TRANSACTIONS
# ------------------------------------------------------------

# Remove exact duplicate rows from the dataset.
# This prevents repeated transactions from affecting
# our machine learning model.
df = df.drop_duplicates()

print("\nShape After Removing Duplicates:")
print(df.shape)


# Check the fraud/legitimate distribution again
# after removing duplicate rows.
print("\nClass Distribution After Removing Duplicates:")
print(df["Class"].value_counts())


# ------------------------------------------------------------
# 9. STATISTICAL SUMMARY
# ------------------------------------------------------------

# describe() gives us statistical information such as:
# count, mean, standard deviation, minimum, maximum
# and percentile values.
print("\nStatistical Summary:")
print(df.describe())


# ------------------------------------------------------------
# 10. VISUALIZE FRAUD VS LEGITIMATE TRANSACTIONS
# ------------------------------------------------------------

# Import Matplotlib for creating graphs.
import matplotlib.pyplot as plt


# Count the number of transactions in each class.
class_counts = df["Class"].value_counts()


# Create a bar chart.
plt.figure(figsize=(6, 4))

class_counts.plot(kind="bar")

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=0)

plt.show()


# ------------------------------------------------------------
# 11. VISUALIZE TRANSACTION AMOUNTS
# ------------------------------------------------------------

# Create a histogram to understand how transaction
# amounts are distributed.
plt.figure(figsize=(8, 5))

plt.hist(df["Amount"], bins=50)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.show()


# ------------------------------------------------------------
# 12. SEPARATE FEATURES AND TARGET
# ------------------------------------------------------------

# X contains the information that the ML model will use
# to make predictions.
#
# We remove "Class" because Class is the answer
# that we want the model to predict.
X = df.drop("Class", axis=1)


# y contains the answer:
# 0 = Legitimate
# 1 = Fraudulent
y = df["Class"]


print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nTarget Distribution:")
print(y.value_counts())


# ------------------------------------------------------------
# 13. SPLIT DATA INTO TRAINING AND TESTING SETS
# ------------------------------------------------------------

from sklearn.model_selection import train_test_split


# 80% of the data is used for training.
# 20% of the data is kept aside for testing.
#
# random_state=42 ensures we get the same split
# every time we run the program.
#
# stratify=y keeps the fraud/legitimate ratio
# approximately the same in both datasets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())


# ------------------------------------------------------------
# 14. SCALE THE FEATURES
# ------------------------------------------------------------

from sklearn.preprocessing import StandardScaler


# StandardScaler standardizes numerical features
# so that they are on a comparable scale.
#
# This is useful because features such as Time and Amount
# have very different ranges.
scaler = StandardScaler()


# Learn the scaling parameters from the training data
# and transform the training data.
X_train_scaled = scaler.fit_transform(X_train)


# Apply the same scaling learned from the training data
# to the testing data.
#
# We use transform() instead of fit_transform() because
# the test data should remain completely unseen.
X_test_scaled = scaler.transform(X_test)


print("\nScaled Training Data Shape:")
print(X_train_scaled.shape)

print("\nScaled Testing Data Shape:")
print(X_test_scaled.shape)