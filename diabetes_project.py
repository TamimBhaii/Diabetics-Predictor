import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,classification_report


df = pd.read_csv("diabetes.csv")

print(df.head())

# Handle implicit missing values
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zero] = df[cols_with_zero].replace(0, np.nan)

# Target and features
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Preprocessing Pipeline
preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Logistic Regression Model
log_reg_model = LogisticRegression(
    max_iter=1000,
    solver="liblinear"
)

# Full Pipeline
diabetes_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", log_reg_model)
])

# Train Model
diabetes_pipeline.fit(X_train, y_train)

# Evaluation
y_pred = diabetes_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model
with open("diabetes_logistic_pipeline.pkl", "wb") as f:
    pickle.dump(diabetes_pipeline, f)

print("Diabetes prediction pipeline saved as diabetes_logistic_pipeline.pkl")
