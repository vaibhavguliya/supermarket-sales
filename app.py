"""
app.py
Supermarket Sales Analysis and Prediction Using Machine Learning
------------------------------------------------------------------
Streamlit web application that loads the trained model and lets a
user enter transaction details to get an instant predicted total
sales value. Also displays dataset insights and model performance.

Run:
    streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Supermarket Sales Prediction", page_icon="🛒", layout="wide")

SCALED_MODELS = {"Support Vector Regressor", "KNN Regressor", "Artificial Neural Network (ANN)"}


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    encoders = joblib.load("label_encoder.pkl")
    scaler = joblib.load("scaler.pkl")
    model_name = joblib.load("model_name.pkl")
    return model, encoders, scaler, model_name


@st.cache_data
def load_dataset():
    return pd.read_csv("dataset.csv")


try:
    model, encoders, scaler, model_name = load_artifacts()
    artifacts_ready = True
except FileNotFoundError:
    artifacts_ready = False

df = load_dataset()

st.title("🛒 Supermarket Sales Analysis & Prediction")
st.caption("BCA Project — Supermarket Sales Analysis and Prediction Using Machine Learning")

tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔮 Predict Sales", "📈 Model Performance"])

# ------------------------------------------------------------------
# TAB 1: Dashboard
# ------------------------------------------------------------------
with tab1:
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Branches", df["Branch"].nunique())
    col3.metric("Product Lines", df["Product line"].nunique())
    col4.metric("Avg. Rating", round(df["Rating"].mean(), 2))

    st.dataframe(df.head(10), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Branch-wise Total Sales**")
        branch_sales = df.groupby("Branch")["Total"].sum()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.barplot(x=branch_sales.index, y=branch_sales.values, ax=ax, hue=branch_sales.index, legend=False, palette="mako")
        ax.set_ylabel("Total Sales")
        st.pyplot(fig)

    with c2:
        st.markdown("**Total Sales by Product Line**")
        line_sales = df.groupby("Product line")["Total"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.barplot(x=line_sales.values, y=line_sales.index, ax=ax, hue=line_sales.index, legend=False, palette="viridis")
        ax.set_xlabel("Total Sales")
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Correlation Heatmap**")
        num_cols = ["Unit price", "Quantity", "Tax 5%", "Total", "cogs", "gross income", "Rating"]
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
        st.pyplot(fig)

    with c4:
        st.markdown("**Payment Method Split**")
        pay_counts = df["Payment"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(pay_counts.values, labels=pay_counts.index, autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig)

# ------------------------------------------------------------------
# TAB 2: Prediction
# ------------------------------------------------------------------
with tab2:
    st.subheader("Predict Total Sales for a New Transaction")

    if not artifacts_ready:
        st.warning("Model artifacts not found. Run `python train_model.py` first to generate "
                   "model.pkl, label_encoder.pkl, scaler.pkl, and model_name.pkl.")
    else:
        st.info(f"Using best-performing model: **{model_name}**")

        col1, col2, col3 = st.columns(3)
        with col1:
            branch = st.selectbox("Branch", sorted(df["Branch"].unique()))
            city = st.selectbox("City", sorted(df["City"].unique()))
            customer_type = st.selectbox("Customer Type", sorted(df["Customer type"].unique()))
        with col2:
            gender = st.selectbox("Gender", sorted(df["Gender"].unique()))
            product_line = st.selectbox("Product Line", sorted(df["Product line"].unique()))
            payment = st.selectbox("Payment Method", sorted(df["Payment"].unique()))
        with col3:
            unit_price = st.number_input("Unit Price", min_value=1.0, max_value=500.0, value=50.0, step=0.5)
            quantity = st.number_input("Quantity", min_value=1, max_value=50, value=5, step=1)
            rating = st.slider("Expected Customer Rating", 4.0, 10.0, 7.0, 0.1)

        if st.button("Predict Total Sales", type="primary"):
            input_df = pd.DataFrame([{
                "Branch": branch, "City": city, "Customer type": customer_type,
                "Gender": gender, "Product line": product_line,
                "Unit price": unit_price, "Quantity": quantity,
                "Payment": payment, "Rating": rating,
            }])

            for col, le in encoders.items():
                input_df[col] = le.transform(input_df[col])

            feature_order = ["Branch", "City", "Customer type", "Gender", "Product line",
                              "Unit price", "Quantity", "Payment", "Rating"]
            X_input = input_df[feature_order]

            if model_name in SCALED_MODELS:
                X_input = scaler.transform(X_input)

            prediction = model.predict(X_input)[0]
            st.success(f"### Predicted Total Sales: **${prediction:,.2f}**")

# ------------------------------------------------------------------
# TAB 3: Model Performance
# ------------------------------------------------------------------
with tab3:
    st.subheader("Model Comparison")
    try:
        results_df = pd.read_csv("model_results.csv")
        st.dataframe(results_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=results_df, x="R2 Score", y="Model", ax=ax, hue="Model", legend=False, palette="crest")
        ax.set_title("Model Comparison — R² Score")
        st.pyplot(fig)
    except FileNotFoundError:
        st.warning("model_results.csv not found. Run `python train_model.py` first.")
