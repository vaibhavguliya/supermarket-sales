# Supermarket Sales Analysis and Prediction Using Machine Learning

A BCA final-year project that analyses historical supermarket transaction
data and predicts total sales value using Machine Learning regression
models, with a Streamlit web application for interactive predictions
and dashboards.

## Project Files

| File | Description |
|---|---|
| `dataset.csv` | Supermarket sales dataset (1,000 transactions, 17 features) |
| `train_model.py` | Cleans the data, trains 6 regression models, saves the best one |
| `app.py` | Streamlit web app — dashboard, prediction form, model comparison |
| `requirements.txt` | Python dependencies |
| `model.pkl` | Saved best-performing model (created after running `train_model.py`) |
| `label_encoder.pkl` | Saved label encoders for categorical features |
| `scaler.pkl` | Saved feature scaler |
| `model_name.pkl` | Name of the best-performing model |
| `model_results.csv` | Comparison table of all 6 models' evaluation metrics |

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Train the models (creates model.pkl, label_encoder.pkl, scaler.pkl,
   model_name.pkl, model_results.csv):
   ```
   python train_model.py
   ```

3. Launch the web application:
   ```
   streamlit run app.py
   ```

4. Open the local URL Streamlit prints (usually `http://localhost:8501`)
   in your browser.

## Models Compared

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)
- K-Nearest Neighbors (KNN) Regressor
- Artificial Neural Network (ANN / MLPRegressor)

Each model is evaluated using MAE, MSE, RMSE, and R² Score on a held-out
20% test split. The best-performing model (by R² Score) is automatically
selected and used in the Streamlit prediction tab.

## Dataset

The dataset (`dataset.csv`) contains supermarket transaction records with
the following fields: Invoice ID, Branch, City, Customer type, Gender,
Product line, Unit price, Quantity, Tax 5%, Total, Date, Time, Payment,
cogs, gross margin percentage, gross income, and Rating.
