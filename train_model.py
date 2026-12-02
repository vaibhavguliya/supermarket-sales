"""
train_model.py
Supermarket Sales Analysis and Prediction Using Machine Learning
------------------------------------------------------------------
Loads the supermarket sales dataset, cleans and preprocesses it,
trains six regression models, evaluates them, and saves the
best-performing model (plus encoders and scaler) to disk for use
in app.py (the Streamlit prediction interface).

Run:
    python train_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "dataset.csv"
FEATURES = ["Branch", "City", "Customer type", "Gender", "Product line",
            "Unit price", "Quantity", "Payment", "Rating"]
TARGET = "Total"
CATEGORICAL_COLS = ["Branch", "City", "Customer type", "Gender", "Product line", "Payment"]
SCALED_MODELS = {"Support Vector Regressor", "KNN Regressor", "Artificial Neural Network (ANN)"}


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess(df):
    # Missing values
    missing = df.isnull().sum().sum()
    print(f"Missing values found: {missing}")
    df = df.dropna().reset_index(drop=True)

    # Duplicate removal
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows")

    return df


def encode_features(df):
    encoders = {}
    data = df.copy()
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        encoders[col] = le
    return data, encoders


def build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
        "Support Vector Regressor": SVR(kernel="rbf", C=100),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=7),
        "Artificial Neural Network (ANN)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=42),
    }


def train_and_evaluate(data):
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = build_models()
    results = []
    fitted = {}

    for name, model in models.items():
        if name in SCALED_MODELS:
            model.fit(X_train_s, y_train)
            pred = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, pred)

        results.append({"Model": name, "MAE": round(mae, 3), "MSE": round(mse, 3),
                         "RMSE": round(rmse, 3), "R2 Score": round(r2, 4)})
        fitted[name] = model

    results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    return results_df, fitted, scaler


def main():
    df = load_data()
    df = preprocess(df)
    data, encoders = encode_features(df)

    results_df, fitted_models, scaler = train_and_evaluate(data)

    print("\nModel Comparison:")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (R2 = {results_df.iloc[0]['R2 Score']})")

    # Save artifacts for the Streamlit app
    joblib.dump(best_model, "model.pkl")
    joblib.dump(encoders, "label_encoder.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(best_name, "model_name.pkl")
    results_df.to_csv("model_results.csv", index=False)

    print("\nSaved model.pkl, label_encoder.pkl, scaler.pkl, model_name.pkl, model_results.csv")


if __name__ == "__main__":
    main()
