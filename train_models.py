import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Create saved_models folder if it doesn't exist
os.makedirs("saved_models", exist_ok=True)


# ==========================================
# 1. DIABETES PREDICTION MODEL
# ==========================================

print("\nTraining Diabetes Model...")

diabetes = pd.read_csv("datasets/diabetes.csv")

print("Diabetes Dataset Shape:", diabetes.shape)
print("Columns:", diabetes.columns.tolist())

X = diabetes.drop("Outcome", axis=1)
y = diabetes["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

diabetes_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="linear"))
])

diabetes_model.fit(X_train, y_train)

prediction = diabetes_model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Diabetes Accuracy:", round(accuracy * 100, 2), "%")

with open("saved_models/diabetes_model.sav", "wb") as file:
    pickle.dump(diabetes_model, file)

print("Diabetes Model Saved Successfully!")


# ==========================================
# 2. HEART DISEASE PREDICTION MODEL
# ==========================================

print("\nTraining Heart Disease Model...")

heart = pd.read_csv("datasets/heart.csv")

print("Heart Dataset Shape:", heart.shape)
print("Columns:", heart.columns.tolist())

X = heart.drop("target", axis=1)
y = heart["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

heart_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

heart_model.fit(X_train, y_train)

prediction = heart_model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Heart Disease Accuracy:", round(accuracy * 100, 2), "%")

with open("saved_models/heart_disease_model.sav", "wb") as file:
    pickle.dump(heart_model, file)

print("Heart Disease Model Saved Successfully!")


# ==========================================
# 3. PARKINSON'S PREDICTION MODEL
# ==========================================

print("\nTraining Parkinson's Model...")

parkinsons = pd.read_csv("datasets/parkinsons.csv")

print("Parkinson's Dataset Shape:", parkinsons.shape)
print("Columns:", parkinsons.columns.tolist())

X = parkinsons.drop(["name", "status"], axis=1)
y = parkinsons["status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

parkinsons_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(kernel="linear"))
])

parkinsons_model.fit(X_train, y_train)

prediction = parkinsons_model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Parkinson's Accuracy:", round(accuracy * 100, 2), "%")

with open("saved_models/parkinsons_model.sav", "wb") as file:
    pickle.dump(parkinsons_model, file)

print("Parkinson's Model Saved Successfully!")


print("\n====================================")
print("ALL MODELS TRAINED SUCCESSFULLY!")
print("====================================")