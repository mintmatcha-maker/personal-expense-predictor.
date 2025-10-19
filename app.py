import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from expense_model import train_models, predict

st.set_page_config(page_title="Personal Expense Predictor", layout="centered")
st.title("💰 Personal Expense Predictor Using Machine Learning")

st.markdown("Upload a CSV file with columns: Date, Category, Amount, Income (optional)")

uploaded = st.file_uploader("Upload CSV", type=['csv'])
if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Data Preview")
    st.dataframe(df.head())

    if st.button("Train Models"):
        lr, rf = train_models(df)
        st.success("✅ Models trained successfully!")
        income = st.number_input("Enter expected income for next period", min_value=0.0)
        if st.button("Predict Expense"):
            lr_pred = predict(lr, income)
            rf_pred = predict(rf, income)
            st.write(f"Predicted Expense (Linear Regression): ₹{lr_pred:.2f}")
            st.write(f"Predicted Expense (Random Forest): ₹{rf_pred:.2f}")

            if 'Category' in df.columns:
                st.subheader("Category-wise Expense Distribution")
                fig, ax = plt.subplots()
                df.groupby('Category')['Amount'].sum().plot.pie(autopct='%1.1f%%', ax=ax)
                ax.set_ylabel('')
                st.pyplot(fig)
else:
    st.info("Please upload your CSV file to begin.")
