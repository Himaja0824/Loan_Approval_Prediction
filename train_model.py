
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/train.csv")

# Remove Loan_ID because it is not useful for prediction
df = df.drop("Loan_ID", axis=1)

# Replace 3+ with 3 in Dependents
df["Dependents"] = df["Dependents"].replace("3+", "3")

# Separate numerical and categorical columns
numerical_cols = df.select_dtypes(include=["number"]).columns
categorical_cols = df.select_dtypes(include=["str"]).columns

# Fill missing numerical values with median
for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with mode
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Display results
print("Missing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

print("\nCleaned Dataset:")
print(df.head())


# STEP 3: MACHINE LEARNING MODEL TRAINING

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Separate input and output
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"].map({"Y": 1, "N": 0})

# Identify columns
num_cols = X.select_dtypes(include=["number"]).columns
cat_cols = X.select_dtypes(include=["str"]).columns

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, random_state=42
    ),
    "SVM": SVC()
}

# Train and evaluate
results = {}

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy

    print("\n", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

# Compare models
print("\nMODEL ACCURACY COMPARISON")

for name, accuracy in results.items():
    print(name, ":", round(accuracy * 100, 2), "%")

best_model = max(results, key=results.get)
print("\nBest Model:", best_model)


import os
import joblib

# Create models folder
os.makedirs("models", exist_ok=True)

# Save best model
best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

best_pipeline.fit(X_train, y_train)

joblib.dump(best_pipeline, "models/loan_prediction_model.pkl")

print("\nBest model saved successfully!")
print("\nBest Model:", best_model)


# Save the best model

import os
import joblib

os.makedirs("models", exist_ok=True)

best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

best_pipeline.fit(X_train, y_train)

joblib.dump(
    best_pipeline,
    "models/loan_prediction_model.pkl"
)

print("\nBest model saved successfully!")
