"""
Train and save the best machine learning model
for each disease prediction task.

Author: Palash Gupta
"""

import joblib
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
def build_preprocessor(df, target_column):
    """Create a reusable preprocessing pipeline for mixed-type datasets."""

    X = df.drop(columns=[target_column])

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


def save_best_model(best_model, best_model_name, best_accuracy, neural, neural_accuracy, scaler, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    if neural_accuracy > best_accuracy:
        print(f"\nBest overall model: Neural Network ({neural_accuracy:.2%})")
        neural.save(os.path.join(output_dir, "model.keras"))
    else:
        print(f"\nBest overall model: {best_model_name} ({best_accuracy:.2%})")
        joblib.dump(best_model, os.path.join(output_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
    print(f"Model and scaler saved to '{output_dir}'")



def train_binary_pipeline(df, target_column, output_dir):
    print(f"\nPreparing dataset for training...")
    print(f"Features: {df.shape[1] - 1}")
    print(f"Samples: {df.shape[0]}")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    best_model, best_model_name, best_accuracy = train_classical_models(
        X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
    )

    neural, neural_accuracy = train_neural_network(
        X_train_scaled, X_test_scaled, y_train, y_test
    )

    save_best_model(
        best_model,
        best_model_name,
        best_accuracy,
        neural,
        neural_accuracy,
        scaler,
        output_dir,
    )


def train_classical_models(X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    print("\nTraining classical machine learning models...")

    for model_name, model in models.items():
        if model_name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            accuracy = model.score(X_test_scaled, y_test)
        else:
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)

        print(f"{model_name}: {accuracy:.2%}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = model_name

    print(f"\nBest classical model: {best_model_name} ({best_accuracy:.2%})")

    return best_model, best_model_name, best_accuracy


def train_neural_network(X_train_scaled, X_test_scaled, y_train, y_test):
    neural = Sequential([
        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    neural.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    neural.fit(X_train_scaled, y_train, epochs=100, batch_size=32, verbose=0)

    _, accuracy = neural.evaluate(X_test_scaled, y_test, verbose=0)

    print(f"Neural Network: {accuracy:.2%}")

    return neural, accuracy



def train_diabetes():
    print("\nTraining Diabetes Model...")
    df = pd.read_csv("data/diabetes.csv")
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

    columns_with_zero = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    df[columns_with_zero] = df[columns_with_zero].replace(0, pd.NA)
    for column in columns_with_zero:
        df[column] = df[column].fillna(df[column].median())

    print("\nMissing values after preprocessing:")
    print(df.isnull().sum())

    train_binary_pipeline(df, "Outcome", "models/diabetes")
    print("Diabetes model saved successfully.")


def train_heart():
    print("\nTraining Heart Disease Model...")

    df = pd.read_csv("data/heart_disease_uci.csv")
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

    # Remove identifier
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Convert target to binary
    df["num"] = (df["num"] > 0).astype(int)

    # Fill missing numeric values
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        if col != "num":
            df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # One-hot encode categorical features
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    train_binary_pipeline(df, "num", "models/heart")

    print("Heart disease model saved successfully.")


def train_kidney():
    print("\nTraining Kidney Disease Model...")
    df = pd.read_csv("data/kidney_disease.csv")
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    # Strip whitespace from string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()
    # Convert pcv, wc, rc to numeric
    for col in ["pcv", "wc", "rc"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Drop rows with missing classification
    df = df.dropna(subset=["classification"])
    # Fill categorical columns with mode, numeric with median
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.drop("classification")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in categorical_cols:
        df[col] = df[col].replace("?", pd.NA)
        df[col] = df[col].fillna(df[col].mode(dropna=True)[0])
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    # Encode categorical columns as in the notebook
    # Example encoding as per standard kidney-disease datasets:
    encoding_map = {
        "yes": 1, "no": 0, "present": 1, "notpresent": 0,
        "abnormal": 1, "normal": 0, "good": 1, "poor": 0,
        "ckd": 1, "notckd": 0, "": pd.NA
    }
    for col in categorical_cols:
        df[col] = df[col].replace(encoding_map)
    # Drop 'id' column if present
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    # Convert classification to integer
    df["classification"] = df["classification"].replace(encoding_map)
    df["classification"] = df["classification"].astype(int)
    train_binary_pipeline(df, "classification", "models/kidney")
    print("Kidney disease model saved successfully.")


def main():

    print("=" * 50)
    print("Training Disease Prediction Models")
    print("=" * 50)

    train_diabetes()
    train_heart()
    train_kidney()

    print("\nAll models trained successfully!")


if __name__ == "__main__":
    main()